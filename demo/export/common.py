###
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.student import Student

SAMPLE_RATE = 16000
WINDOW = 64600
HOP = 32000
###
INPUT_LEVEL_DB = -18.5
DEFAULT_VERSION = 'v3'
MIN_PROB = 1e-6
DEFAULT_MODELS_DIR = ROOT / 'demo' / 'web' / 'public' / 'models'
DEFAULT_CONFIG = ROOT / 'config' / 'Student-S.conf'


def load_config(path):
    with open(path, 'r') as f:
        return json.load(f)


def student_keys(config):
    keys = [k for k in config if re.fullmatch(r'student\d+', k)]
    return sorted(keys, key=lambda k: int(k[len('student'):]))


def resolve(path):
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


###
def load_students(config, checkpoint_dir=None, checkpoint_pattern=None):
    students = {}
    for i, key in enumerate(student_keys(config), start=1):
        path = resolve(config[key]['model_path'])
        if checkpoint_dir is not None:
            ###
            name = checkpoint_pattern.format(i=i) if checkpoint_pattern else path.name
            path = Path(checkpoint_dir) / name
        model = Student(config[key]['model_config'])
        state = torch.load(path, map_location='cpu', weights_only=True)
        model.load_state_dict(state)
        model.eval()
        students[key] = model
    return students


def load_ens_weight(path, n):
    if path is None:
        return torch.full((n,), 1.0 / n)
    w = torch.load(path, map_location='cpu', weights_only=False)
    w = torch.as_tensor(np.asarray(w), dtype=torch.float32).flatten()
    if w.numel() != n:
        raise ValueError(f'Ensemble weight has {w.numel()} values but config has {n} students')
    return w


###
def normalize_level(audio):
    rms = audio.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-5)
    return (audio * (10 ** (INPUT_LEVEL_DB / 20) / rms)).clamp(-1.0, 1.0)


def log_odds(probs):
    logp = probs.clamp(min=MIN_PROB).log()
    return logp, logp[:, 1] - logp[:, 0]


class Ensemble(nn.Module):
    def __init__(self, students, weight):
        super().__init__()
        self.students = nn.ModuleList(students)
        self.register_buffer('weight', weight.clone())

    def forward(self, audio):
        ###
        audio = normalize_level(audio)
        logits = torch.stack([m(audio) for m in self.students], dim=1)
        ###
        return log_odds(torch.einsum('ijk,j->ik', logits.softmax(dim=-1), self.weight))


class Single(nn.Module):
    def __init__(self, student):
        super().__init__()
        self.student = student

    def forward(self, audio):
        ###
        return log_odds(self.student(normalize_level(audio)).softmax(dim=-1))


###
def build_models(config, checkpoint_dir=None, ens_weight_path=None, version=DEFAULT_VERSION, checkpoint_pattern=None):
    students = load_students(config, checkpoint_dir, checkpoint_pattern)
    keys = list(students)
    weight = load_ens_weight(ens_weight_path, len(keys))
    models = {f'aas-ensemble-{version}': (Ensemble([students[k] for k in keys], weight).eval(),
                                          {'students': keys, 'ens_weight': weight.tolist()})}
    for k in keys:
        models[f'aas-{k}-{version}'] = (Single(students[k]).eval(), {'students': [k]})
    return models


def pad(x, max_len=WINDOW):
    n = x.shape[0]
    if n >= max_len:
        return x[:max_len]
    reps = int(max_len / n) + 1
    return np.tile(x, reps)[:max_len]


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def manifest_path(models_dir):
    return Path(models_dir) / 'manifest.json'


def read_manifest(models_dir):
    p = manifest_path(models_dir)
    if p.exists():
        with open(p, 'r') as f:
            return json.load(f)
    return None


def write_manifest(models_dir, manifest):
    with open(manifest_path(models_dir), 'w') as f:
        json.dump(manifest, f, indent=2)
        f.write('\n')


def ort_session(path):
    import onnxruntime as ort
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), opts, providers=['CPUExecutionProvider'])


def read_protocol(path):
    keys, labels = [], []
    with open(path, 'r') as f:
        for line in f:
            parts = line.strip().split(' ')
            if len(parts) < 5:
                continue
            keys.append(parts[1])
            labels.append(1 if parts[4] == 'bonafide' else 0)
    return keys, np.asarray(labels)


def split_paths(database_path, split, track='LA'):
    db = resolve(database_path)
    proto = db / f'ASVspoof2019_{track}_cm_protocols' / f'ASVspoof2019.{track}.cm.{split}.{"trl" if split != "train" else "trn"}.txt'
    audio_dir = db / f'ASVspoof2019_{track}_{split}' / 'flac'
    return proto, audio_dir


def iter_batches(keys, audio_dir, batch_size=32, limit=None):
    import soundfile as sf
    if limit is not None:
        keys = keys[:limit]
    for i in range(0, len(keys), batch_size):
        chunk = keys[i:i + batch_size]
        batch = np.stack([pad(sf.read(str(audio_dir / f'{k}.flac'), dtype='float32')[0]) for k in chunk])
        yield chunk, batch.astype(np.float32)
