###
import argparse
from pathlib import Path

import numpy as np
import onnx
import torch

###
from common import (DEFAULT_CONFIG, DEFAULT_MODELS_DIR, DEFAULT_VERSION, HOP, INPUT_LEVEL_DB, SAMPLE_RATE, WINDOW, build_models, load_config,
                    ort_session, read_manifest, sha256, write_manifest)


def export_one(module, path, opset):
    dummy = torch.zeros(1, WINDOW)
    torch.onnx.export(
        module, (dummy,), str(path),
        dynamo=False,
        input_names=['audio'],
        output_names=['logits', 'score'],
        dynamic_axes={'audio': {0: 'N'}, 'logits': {0: 'N'}, 'score': {0: 'N'}},
        opset_version=opset,
        do_constant_folding=True,
    )
    onnx.checker.check_model(onnx.load(str(path)))


def smoke_check(module, path):
    x = np.random.default_rng(0).uniform(-0.5, 0.5, size=(3, WINDOW)).astype(np.float32)
    with torch.no_grad():
        ref = module(torch.from_numpy(x))[0].numpy()
    out = ort_session(path).run(['logits'], {'audio': x})[0]
    return float(np.max(np.abs(ref - out)))


def main():
    p = argparse.ArgumentParser(description='Export the ensemble and each student to ONNX for the web demo.')
    p.add_argument('--config', default=str(DEFAULT_CONFIG))
    p.add_argument('--checkpoint-dir', default=None, help='Folder with the student .pth files (default: model_path in config)')
    ###
    p.add_argument('--checkpoint-pattern', default=None, help='File name with {i} = student position, e.g. "student{i}_epoch_34_0.197.pth"')
    p.add_argument('--ens-weight', default=None, help='best_ens_weight.pt (default: uniform weights)')
    p.add_argument('--out', default=str(DEFAULT_MODELS_DIR))
    ###
    p.add_argument('--version', default=DEFAULT_VERSION)
    p.add_argument('--opset', type=int, default=17)
    args = p.parse_args()

    if args.ens_weight is None:
        print('WARNING: no --ens-weight given, using uniform ensemble weights')

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    config = load_config(args.config)
    ###
    models = build_models(config, args.checkpoint_dir, args.ens_weight, args.version, args.checkpoint_pattern)

    old = read_manifest(out) or {}
    old_models = {m['id']: m for m in old.get('models', [])}
    entries = []
    for model_id, (module, meta) in models.items():
        path = out / f'{model_id}.onnx'
        export_one(module, path, args.opset)
        diff = smoke_check(module, path)
        digest = sha256(path)
        prev = old_models.get(model_id, {})
        same = prev.get('sha256') == digest
        entries.append({
            'id': model_id,
            'onnx': path.name,
            'sha256': digest,
            'size_bytes': path.stat().st_size,
            **meta,
            'calibration': prev.get('calibration') if same else None,
            'eval_eer': prev.get('eval_eer') if same else None,
            ###
            'calibrated_on': prev.get('calibrated_on') if same else None,
        })
        print(f'{model_id}: {path.stat().st_size / 1024:.0f} KiB, torch vs onnxruntime max |diff| = {diff:.2e}')

    write_manifest(out, {
        'default': f'aas-ensemble-{args.version}',
        'sample_rate': SAMPLE_RATE,
        'window': WINDOW,
        'hop': HOP,
        ###
        'input_level_db': INPUT_LEVEL_DB,
        'checkpoints': [args.checkpoint_dir, args.checkpoint_pattern],
        'label_index_bonafide': 1,
        'trained_on': 'ASVspoof2019 LA',
        'models': entries,
    })
    print(f'Wrote {out / "manifest.json"}')


if __name__ == '__main__':
    main()
