import os
import random
import sys
import json
import hashlib
import functools
import dataclasses
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.nn import functional as F
from importlib import import_module
from tqdm.auto import tqdm

from data_utils.rawboost_aug import RawBoostConfig
from data_utils.ASVspoof2019 import Dataset_ASVspoof2019_train, Dataset_ASVspoof2019_devNeval, genSpoof_list
from utils.sam import SAM

_FP_IGNORE_TOP = {'eval_output', 'eval_all_best', 'patience'}
_FP_IGNORE_STUDENT = {'model_path'}

def str_to_bool(val):
    val = val.lower()
    if val in ('y', 'yes', 't', 'true', 'on', '1'):
        return True
    if val in ('n', 'no', 'f', 'false', 'off', '0'):
        return False
    raise ValueError(f'Invalid truth value {val}.')

def cosine_annealing(step, total_steps, lr_max, lr_min):
    return lr_min + (lr_max - lr_min)*0.5*(1 + np.cos(step / total_steps * np.pi))

def keras_decay(step, decay=0.0001):
    return 1. / (1. + decay*step)

def kl_div(log_p, log_q, dim=1):
    return (log_p.exp() * (log_p - log_q)).sum(dim=dim)

def js_div(log_p, log_q):
    log_m = torch.logsumexp(torch.stack([log_p, log_q]), dim=0) - torch.log(torch.tensor(2.0))
    
    return 0.5 * kl_div(log_p, log_m) + 0.5 * kl_div(log_q, log_m)

@torch.no_grad()
def collect_log_probs(model, dl, device='cpu', desc=None):
    mode = model.training
    model.eval()
    out = []
    for item in tqdm(dl, desc=desc, leave=False, disable=desc is None):
        o = model(item[0].to(device))
        o = o[1] if isinstance(o, tuple) else o
        out.append(F.log_softmax(o, dim=-1).cpu())
    model.train(mode)

    return torch.cat(out)

###
@functools.lru_cache(maxsize=None)
def _teacher_content_hash(teacher_checkpoints):
    h = hashlib.sha1()
    for c in teacher_checkpoints:
        h.update(os.path.basename(c).encode())
        with open(c, 'rb') as f:
            for chunk in iter(lambda: f.read(1 << 20), b''):
                h.update(chunk)
    return h.hexdigest()

def teacher_content_hash(teacher_checkpoints):
    return _teacher_content_hash(tuple(str(c) for c in teacher_checkpoints))

def teacher_cache_dir(seed, train_dl, teacher_config, teacher_checkpoints, root='./models/checkpoints'):
    ds = train_dl.dataset
    rb = ds.rawboost_config
    key = {
        'seed': seed,
        'batch_size': train_dl.batch_size,
        'num_workers': train_dl.num_workers,
        'drop_last': train_dl.drop_last,
        'train_dir': Path(ds.base_dir).name,
        'n_train': len(ds),
        'cut': ds.cut,
        'rawboost_algo': ds.rawboost_algo,
        'rawboost_proba': ds.rawboost_proba,
        'rawboost_config': {f.name: getattr(rb, f.name) for f in dataclasses.fields(rb)},
        'teacher_model_config': teacher_config['model_config'],
        'teacher_chkps': [os.path.basename(c) for c in teacher_checkpoints],
        'teacher_content': teacher_content_hash(teacher_checkpoints)
    }
    h = hashlib.sha1(json.dumps(key, sort_keys=True).encode()).hexdigest()[:8]
    d = Path(root) / f'teacher_cache_seed{seed}_bs{train_dl.batch_size}_A{len(teacher_checkpoints)}_{h}'
    d.mkdir(parents=True, exist_ok=True)

    meta = d / 'meta.json'
    if not meta.is_file():
        with open(meta, 'w') as f:
            json.dump(key, f, indent=2)

    return d

def cache_anchor_log_probs(teacher_model, teacher_checkpoints, dl, save_path, seed, val_idx, device='cpu'):
    res = []
    for k, c in enumerate(tqdm(teacher_checkpoints, desc='Caching teacher anchors', leave=False)):
        teacher_model.load_state_dict(torch.load(c, map_location=device, weights_only=True))
        res.append(collect_log_probs(teacher_model, dl, device, desc=f'Anchor C_{k}'))
    log_p = torch.stack(res)

    os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
    torch.save({
        'log_p': log_p,
        'seed': seed,
        'val_idx': list(val_idx),
        'chkps': [os.path.basename(c) for c in teacher_checkpoints],
        'content': teacher_content_hash(teacher_checkpoints)
    }, save_path)

    return log_p

def load_anchor_cache(path, val_idx, teacher_checkpoints):
    d = torch.load(path, map_location='cpu')
    assert d['val_idx'] == list(val_idx), f'Anchor cache {path} was built on a different validation subset (seed {d["seed"]}).'
    assert d['chkps'] == [os.path.basename(c) for c in teacher_checkpoints], f'Anchor cache {path} was built on different teacher checkpoints.'
    assert d.get('content') == teacher_content_hash(teacher_checkpoints), f'Anchor cache {path} was built on different teacher checkpoint contents (or predates content hashing).'

    return d['log_p']

def epoch_seed(seed, epoch):
    return int(np.random.SeedSequence([seed, epoch]).generate_state(1)[0])

def reseed_loader(dl, seed):
    random.seed(seed)
    np.random.seed(seed)
    dl.generator.manual_seed(seed)

class TeacherTrainCache:
    def __init__(self, path, anchor_name, e_seed):
        '''
        path:        file of this epoch's cache (train_ep{epoch}_C{index}.pth), loaded if it already exists
        anchor_name: file name of the teacher checkpoint (e.g. 99.pth); a cache from another checkpoint is ignored
        e_seed:      seed of this epoch; a cache from another seed is ignored because its batches would differ
        
        Holds the teacher logits of one epoch, batch by batch: the first student records them, the others reuse them.
        This avoids teacher being loaded and run every student every epoch.
        At each epoch, because of Data Augmentation and BatchResampler, input data might be different. Therefore, at each epoch, teacher must be cached with its seed to save the correct state.    
        '''
        self.path = Path(path)
        self.anchor_name = anchor_name
        self.e_seed = e_seed
        self.idx, self.x_sum, self.logits = [], [], []
        self.dirty = False

        if self.path.is_file():
            d = torch.load(self.path, map_location='cpu')
            if d['anchor'] == anchor_name and d['epoch_seed'] == e_seed:
                self.idx, self.x_sum, self.logits = d['idx'], d['x_sum'], d['logits']

    @property
    def n_cached(self):
        return len(self.logits)

    def lookup(self, k, idx, x_sum):
        if k < self.n_cached and torch.equal(self.idx[k], idx) and \
                abs(self.x_sum[k] - x_sum) <= 1e-6 * max(1.0, abs(x_sum)):
            return self.logits[k]

        return None

    def store(self, k, idx, x_sum, logits):
        entry = (idx.clone(), x_sum, logits.detach().float().cpu())
        if k < self.n_cached:
            self.idx[k], self.x_sum[k], self.logits[k] = entry
        elif k == self.n_cached:
            self.idx.append(entry[0])
            self.x_sum.append(entry[1])
            self.logits.append(entry[2])
        else:
            return
        self.dirty = True

    def finish(self, n_batches):
        if self.n_cached > n_batches:
            del self.idx[n_batches:], self.x_sum[n_batches:], self.logits[n_batches:]
            self.dirty = True

        if self.dirty and self.n_cached == n_batches:
            tmp = self.path.with_name(self.path.name + '.tmp')
            torch.save({
                'anchor': self.anchor_name,
                'epoch_seed': self.e_seed,
                'idx': self.idx,
                'x_sum': self.x_sum,
                'logits': self.logits
            }, tmp)
            os.replace(tmp, self.path)
            self.dirty = False

class ClassroomCache:
    def __init__(self, n_students: int, n_samples: int, n_classes: int=2):
        '''
        n_students: number of students in the ensemble
        n_samples:  number of training samples; a sample's dataset index is its position in the cache
        n_classes:  number of output classes (2: spoof = 0, bonafide = 1)
        
        Stores each student's latest probabilities for every training sample (on CPU).
        get() returns the weighted average of the other students, used as the classroom target in the loss.
        '''
        self.n = n_students
        self.probs = torch.zeros(n_students, n_samples, n_classes)
        self.filled = [False] * n_students

    @torch.no_grad()
    def update(self, s: int, idx: torch.Tensor, student_logits: torch.Tensor):
        self.probs[s, idx.cpu()] = F.softmax(student_logits.detach(), dim=-1).cpu()

    def mark_filled(self, s: int):
        self.filled[s] = True

    def get(self, s: int, idx: torch.Tensor, device, ens_weight=None):
        others = [j for j in range(self.n) if j != s and self.filled[j]]
        if not others:
            return None

        if ens_weight is None:
            w = torch.ones(len(others))
        else:
            w = torch.as_tensor([ens_weight[j] for j in others], dtype=torch.float32)

        w = w / w.sum()
        classroom = torch.tensordot(w, self.probs[others][:, idx.cpu()], dims=1)

        return classroom.to(device)

def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def get_model(model_config: dict, model: str='Student', device: torch.device=torch.device('cpu')):
    if model.lower() == 'student':
        module = import_module(f"models.{model_config['architecture']}")
        _model = getattr(module, "Student")
    elif model.lower() == 'teacher':
        module = import_module(f"models.AASIST.models.AASIST")
        _model = getattr(module, "Model")

    m = _model(model_config).to(device)
    nb_params = sum([param.view(-1).size()[0] for param in m.parameters()])
    print(f"No. model params: {nb_params}")

    return m

def get_loader(
        database_path: str,
        seed: int,
        config: dict,
        **kwargs
) -> list[torch.utils.data.DataLoader]:
    track = config['track']
    prefix_2019 = f'ASVspoof2019.{track}'

    trn_database_path = database_path / f'ASVspoof2019_{track}_train/'
    dev_database_path = database_path / f'ASVspoof2019_{track}_dev/'
    eval_database_path = database_path / f'ASVspoof2019_{track}_eval/'

    trn_list_path = (database_path /
                     "ASVspoof2019_{}_cm_protocols/{}.cm.train.trn.txt".format(
                         track, prefix_2019))
    dev_trial_path = (database_path /
                      "ASVspoof2019_{}_cm_protocols/{}.cm.dev.trl.txt".format(
                          track, prefix_2019))
    eval_trial_path = (
        database_path /
        "ASVspoof2019_{}_cm_protocols/{}.cm.eval.trl.txt".format(
            track, prefix_2019))

    d_label_trn, file_train = genSpoof_list(dir_meta=trn_list_path,
                                            is_train=True,
                                            is_eval=False)
    print("no. training files:", len(file_train))

    train_set = Dataset_ASVspoof2019_train(list_IDs=file_train,
                                           labels=d_label_trn,
                                           base_dir=trn_database_path,
                                           rawboost_config=RawBoostConfig(),
                                           rawboost_algo=kwargs['rawboost_algo'],
                                           rawboost_proba=kwargs['rawboost_proba'])
    gen = torch.Generator()
    gen.manual_seed(seed)

    trn_loader = DataLoader(train_set,
                            batch_size=config['batch_size'],
                            shuffle=True,
                            drop_last=True,
                            pin_memory=torch.cuda.is_available(),
                            num_workers=config.get('num_workers', 0),
                            worker_init_fn=seed_worker,
                            generator=gen)

    _, file_dev = genSpoof_list(dir_meta=dev_trial_path,
                                is_train=False,
                                is_eval=False)
    print("no. validation files:", len(file_dev))

    dev_set = Dataset_ASVspoof2019_devNeval(list_IDs=file_dev,
                                            base_dir=dev_database_path)
    dev_loader = DataLoader(dev_set,
                            batch_size=config["batch_size"],
                            shuffle=False,
                            drop_last=False,
                            pin_memory=torch.cuda.is_available(),
                            num_workers=config.get('num_workers', 0))

    file_eval = genSpoof_list(dir_meta=eval_trial_path,
                              is_train=False,
                              is_eval=True)
    eval_set = Dataset_ASVspoof2019_devNeval(list_IDs=file_eval,
                                             base_dir=eval_database_path)
    eval_loader = DataLoader(eval_set,
                             batch_size=config["batch_size"],
                             shuffle=False,
                             drop_last=False,
                             pin_memory=torch.cuda.is_available(),
                             num_workers=config.get('num_workers', 0))

    return trn_loader, dev_loader, eval_loader

def _get_optimizer(model_parameters, optim_config):
    optimizer_name = optim_config['optimizer'].strip().lower()

    if optimizer_name == 'sgd':
        optimizer = torch.optim.SGD(model_parameters,
                                    lr=optim_config['base_lr'],
                                    momentum=optim_config['momentum'],
                                    weight_decay=optim_config['weight_decay'],
                                    nesterov=optim_config['nesterov']
                                    )

    elif optimizer_name == 'adamw':
        optimizer = torch.optim.AdamW(model_parameters,
                                      lr=optim_config['base_lr'],
                                      betas=optim_config['betas'],
                                      weight_decay=optim_config['weight_decay'],
                                      amsgrad=str_to_bool(optim_config['amsgrad'])
                                      )
    elif optimizer_name == 'adamw+sam':
        base_optimizer = torch.optim.AdamW
        optimizer = SAM(model_parameters,
                        base_optimizer=base_optimizer,
                        lr=optim_config.get('base_lr', 1e-4),
                        rho=optim_config.get('rho', 0.05),
                        betas=optim_config.get('betas', [0.9, 0.999]),
                        weight_decay=optim_config.get('weight_decay', 1e-4),
                        amsgrad=str_to_bool(optim_config.get('amsgrad', 'False'))
                        )
    else:
        print('Un-known optimizer', optimizer_name)
        sys.exit()

    return optimizer

def _get_scheduler(optimizer, optim_config):
    optimizer = getattr(optimizer, 'base_optimizer', optimizer)
    if optim_config['scheduler'] == 'multistep':
        scheduler = torch.optim.lr_scheduler.MultiStepLR(
            optimizer,
            milestones=optim_config['milestones'],
            gamma=optim_config['lr_decay']
        )

    elif optim_config['scheduler'] == 'sgdr':
        pass

    elif optim_config['scheduler'] == 'cosine':
        total_steps = optim_config['epochs'] * optim_config['steps_per_epoch']
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lr_lambda=lambda step: cosine_annealing(
                step,
                total_steps,
                1,
                optim_config['lr_min'] / optim_config['base_lr']
            )
        )

    elif optim_config['scheduler'] == 'keras_decay':
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lr_lambda=lambda step: keras_decay(step)
        )
    
    else:
        scheduler = None
        
    return scheduler

def create_optimizer(model_parameters, optim_config):
    optimizer = _get_optimizer(model_parameters, optim_config)
    scheduler = _get_scheduler(optimizer, optim_config)
    
    return optimizer, scheduler

def bad_anchors(anchor_log_p: torch.Tensor, labels: torch.Tensor, acc_tol: float=0.01):
    pred = anchor_log_p.argmax(-1)
    bal_acc = torch.stack([((p[labels == 1] == 1).float().mean() + (p[labels == 0] == 0).float().mean()) / 2 for p in pred])
    nll = -anchor_log_p.gather(-1, labels.view(1, -1, 1).expand(anchor_log_p.size(0), -1, 1)).squeeze(-1).mean(-1)

    bad = torch.zeros(anchor_log_p.size(0), dtype=torch.bool)
    best_acc, best_nll = bal_acc[0], nll[0]
    for j in range(1, anchor_log_p.size(0)):
        if bal_acc[j] < best_acc - acc_tol and nll[j] > best_nll:
            bad[j] = True
        else:
            best_acc, best_nll = max(best_acc, bal_acc[j]), min(best_nll, nll[j])

    return bad

def GS(
        student_log_p: torch.Tensor,
        anchor_log_p: torch.Tensor,
        current_idx: int=-1,
        threshold: float=0.8,
        eps: float=1e-12,
        desc: str=None,
        bad: torch.Tensor | None = None,
):
    kl = (anchor_log_p.exp() * (anchor_log_p - student_log_p.unsqueeze(0))).sum(-1).mean(-1)
    n_anchors = kl.size(0)

    current_idx = max(current_idx, 0)
    bad = torch.zeros(n_anchors, dtype=torch.bool) if bad is None else bad
    candidates = [current_idx] + [j for j in range(current_idx + 1, n_anchors) if not bad[j]]
    ref = min(candidates, key=lambda j: float(kl[j]))
    if ref != current_idx:
        tqdm.write(desc + f'Outgrown C_{current_idx} (KL {float(kl[current_idx]):.4f}), re-anchored to C_{ref} (KL {float(kl[ref]):.4f})')
    h_i = kl[ref].clamp_min(eps)

    last = ref
    for j in range(ref + 1, n_anchors):
        if bad[j]:
            continue
        r_ij = (kl[j] - h_i) / h_i

        if r_ij > threshold:
            tqdm.write(desc + f'At j={j}, r_ij={float(r_ij):.3f} > thr={threshold}')
            return last
        last = j

    return last

def resume_payload(config, teacher_config, seed, teacher_checkpoints):
    cfg = {k: v for k, v in config.items() if k not in _FP_IGNORE_TOP}
    for k, v in cfg.items():
        if k.startswith('student') and isinstance(v, dict):
            cfg[k] = {kk: vv for kk, vv in v.items() if kk not in _FP_IGNORE_STUDENT}

    return {
        'config': cfg,
        'teacher_config': teacher_config,
        'seed': seed,
        'teacher_chkps': [os.path.basename(c) for c in teacher_checkpoints],
        'teacher_content': teacher_content_hash(teacher_checkpoints)
    }

def config_fingerprint(payload):
    return hashlib.sha1(json.dumps(payload, sort_keys=True).encode()).hexdigest()

def _diff_keys(a, b, prefix=''):
    diffs = []
    for k in sorted(set(a) | set(b)):
        p = f'{prefix}{k}'
        if k not in a or k not in b:
            diffs.append(p)
        elif isinstance(a[k], dict) and isinstance(b[k], dict):
            diffs += _diff_keys(a[k], b[k], p + '.')
        elif a[k] != b[k]:
            diffs.append(p)

    return diffs

def find_resume_run(output_dir, payload):
    fp = config_fingerprint(payload)
    match, closest = None, None
    for state_file in Path(output_dir).glob('*/resume/state.json'):
        with open(state_file, 'r') as f:
            st = json.load(f)
        run_dir = state_file.parent.parent
        if st['fingerprint'] == fp:
            if match is None or st['epoch'] > match[1]['epoch']:
                match = (run_dir, st)
        else:
            d = _diff_keys(payload, st.get('payload', {}))
            if closest is None or len(d) < len(closest[1]):
                closest = (run_dir, d)

    return match, closest

def build_train_state(epoch, current_index, students, optimizers, schedulers, cache, labels_all,
                      ens_weight, ens_weight_hist, best_ens_weight, best, train_dl,
                      no_improve=0, stopped_early=False, stage_state=None):
    return {
        'epoch': epoch,
        'stage_state': stage_state,
        'no_improve': no_improve,
        'stopped_early': stopped_early,
        'current_index': current_index,
        'students': [m.state_dict() for m in students],
        'optim_base': [o.base_optimizer.state_dict() if hasattr(o, 'base_optimizer') else None for o in optimizers],
        'optim': [o.state_dict() for o in optimizers],
        'sched': [sc.state_dict() if sc is not None else None for sc in schedulers],
        'cache_probs': cache.probs,
        'cache_filled': list(cache.filled),
        'labels_all': labels_all,
        'ens_weight': ens_weight,
        'ens_weight_hist': ens_weight_hist,
        'best_ens_weight': best_ens_weight,
        'best': best,
        'rng': {
            'python': random.getstate(),
            'numpy': np.random.get_state(),
            'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            'loader': train_dl.generator.get_state() if train_dl.generator is not None else None
        }
    }

def save_resume_state(run_dir, payload, state):
    d = Path(run_dir) / 'resume'
    d.mkdir(parents=True, exist_ok=True)

    tmp = d / 'last.pth.tmp'
    torch.save(state, tmp)
    os.replace(tmp, d / 'last.pth')

    info = {
        'fingerprint': config_fingerprint(payload),
        'epoch': state['epoch'],
        'current_index': state['current_index'],
        'no_improve': state.get('no_improve', 0),
        'stopped_early': state.get('stopped_early', False),
        'best': state['best'],
        'time': datetime.now().isoformat(timespec='seconds'),
        'payload': payload
    }
    tmp = d / 'state.json.tmp'
    with open(tmp, 'w') as f:
        json.dump(info, f, indent=2)
    os.replace(tmp, d / 'state.json')

def load_resume_state(run_dir):
    return torch.load(Path(run_dir) / 'resume' / 'last.pth', map_location='cpu', weights_only=False)

def restore_train_state(state, students, optimizers, schedulers, cache, labels_all, train_dl):
    for m, sd in zip(students, state['students']):
        m.load_state_dict(sd)
    for o, base_sd, sd in zip(optimizers, state['optim_base'], state['optim']):
        if base_sd is not None:
            o.base_optimizer.load_state_dict(base_sd)
        o.load_state_dict(sd)
    for sc, sd in zip(schedulers, state['sched']):
        if sc is not None and sd is not None:
            sc.load_state_dict(sd)

    cache.probs.copy_(state['cache_probs'])
    cache.filled = list(state['cache_filled'])
    labels_all.copy_(state['labels_all'])

    rng = state['rng']
    random.setstate(rng['python'])
    np.random.set_state(rng['numpy'])
    torch.set_rng_state(rng['torch'])
    if rng['cuda'] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(rng['cuda'])
    if rng['loader'] is not None and train_dl.generator is not None:
        train_dl.generator.set_state(rng['loader'])
