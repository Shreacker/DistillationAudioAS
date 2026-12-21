###
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

###
from common import (DEFAULT_CONFIG, DEFAULT_MODELS_DIR, DEFAULT_VERSION, ROOT, WINDOW, build_models, iter_batches, load_config,
                    ort_session, read_manifest, read_protocol, split_paths, write_manifest)
from synth import SIGNALS, synth

from utils.evaluation import compute_eer

PARITY_TOL = 1e-4


def torch_logits(module, x):
    with torch.no_grad():
        return module(torch.from_numpy(x))[0].numpy()


def ort_logits(session, x):
    return session.run(['logits'], {'audio': x})[0]


def parity_inputs(config, n):
    proto, audio_dir = split_paths(config['database_path'], 'dev', config.get('track', 'LA'))
    if proto.exists() and audio_dir.exists():
        keys, _ = read_protocol(proto)
        rng = np.random.default_rng(0)
        picked = list(rng.choice(keys, size=min(n, len(keys)), replace=False))
        batches = [b for _, b in iter_batches(picked, audio_dir, batch_size=n)]
        return np.concatenate(batches), f'{len(picked)} dev files'
    rng = np.random.default_rng(0)
    x = np.stack([synth(s['kind'], s['seed']) for s in SIGNALS] +
                 [rng.uniform(-0.5, 0.5, WINDOW).astype(np.float32) for _ in range(max(0, n - len(SIGNALS)))])
    return x.astype(np.float32), f'{len(x)} synthetic signals (dataset not found)'


def eval_eer(config, module, session, limit, batch_size):
    proto, audio_dir = split_paths(config['database_path'], 'eval', config.get('track', 'LA'))
    keys, labels = read_protocol(proto)
    if limit:
        keys, labels = keys[:limit], labels[:limit]
    t_scores, o_scores = [], []
    for i, (_, batch) in enumerate(iter_batches(keys, audio_dir, batch_size)):
        ###
        t_scores.append(np.diff(torch_logits(module, batch), axis=1)[:, 0])
        o_scores.append(np.diff(ort_logits(session, batch), axis=1)[:, 0])
        if i % 50 == 0:
            print(f'  eval {min((i + 1) * batch_size, len(keys))}/{len(keys)}', flush=True)
    t, o = np.concatenate(t_scores), np.concatenate(o_scores)
    t_eer = compute_eer(t[labels == 1], t[labels == 0])[0] * 100
    o_eer = compute_eer(o[labels == 1], o[labels == 0])[0] * 100
    return t_eer, o_eer


def write_reference(models_dir, sessions, out_path):
    x = np.stack([synth(s['kind'], s['seed']) for s in SIGNALS])
    expected = {}
    for model_id, session in sessions.items():
        logits = ort_logits(session, x)
        expected[model_id] = {s['name']: {'logits': logits[i].tolist(), 'score': float(logits[i, 1] - logits[i, 0])}
                              for i, s in enumerate(SIGNALS)}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump({'window': WINDOW, 'signals': SIGNALS, 'expected': expected}, f, indent=1)
        f.write('\n')


def main():
    p = argparse.ArgumentParser(description='Check that the exported ONNX models match PyTorch.')
    p.add_argument('--config', default=str(DEFAULT_CONFIG))
    p.add_argument('--checkpoint-dir', default=None)
    ###
    p.add_argument('--checkpoint-pattern', default=None, help='File name with {i} = student position, e.g. "student{i}_epoch_34_0.197.pth"')
    p.add_argument('--ens-weight', default=None)
    p.add_argument('--models-dir', default=str(DEFAULT_MODELS_DIR))
    ###
    p.add_argument('--version', default=DEFAULT_VERSION)
    p.add_argument('--n', type=int, default=50, help='Number of files for the parity check')
    p.add_argument('--eval', action='store_true', help='Also compare EER on the ASVspoof2019 LA eval set')
    p.add_argument('--eval-limit', type=int, default=None)
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--reference', default=str(ROOT / 'demo' / 'web' / 'public' / 'debug' / 'reference.json'))
    args = p.parse_args()

    config = load_config(args.config)
    models_dir = Path(args.models_dir)
    manifest = read_manifest(models_dir)
    if manifest is None:
        sys.exit(f'No manifest.json in {models_dir}; run export_onnx.py first')
    ###
    models = build_models(config, args.checkpoint_dir, args.ens_weight, args.version, args.checkpoint_pattern)
    entries = {m['id']: m for m in manifest['models']}

    x, desc = parity_inputs(config, args.n)
    print(f'Parity check on {desc}')
    ok = True
    sessions = {}
    for model_id, (module, _) in models.items():
        if model_id not in entries:
            print(f'{model_id}: missing from manifest')
            ok = False
            continue
        session = ort_session(models_dir / entries[model_id]['onnx'])
        sessions[model_id] = session
        diff = float(np.max(np.abs(torch_logits(module, x) - ort_logits(session, x))))
        passed = diff < PARITY_TOL
        ok &= passed
        print(f'{model_id}: max |diff| = {diff:.2e} {"PASS" if passed else "FAIL"}')

    if args.eval:
        for model_id, (module, _) in models.items():
            if model_id not in sessions:
                continue
            print(f'Eval EER for {model_id}')
            t_eer, o_eer = eval_eer(config, module, sessions[model_id], args.eval_limit, args.batch_size)
            passed = abs(t_eer - o_eer) <= 0.01
            ok &= passed
            print(f'{model_id}: EER torch {t_eer:.3f}% vs onnxruntime {o_eer:.3f}% {"PASS" if passed else "FAIL"}')
            if not args.eval_limit:
                entries[model_id]['eval_eer'] = round(o_eer, 4)
        write_manifest(models_dir, manifest)

    write_reference(models_dir, sessions, Path(args.reference))
    print(f'Wrote browser reference scores to {args.reference}')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
