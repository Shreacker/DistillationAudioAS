###
import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.signal import butter, fftconvolve, sosfilt

from common import (DEFAULT_CONFIG, DEFAULT_MODELS_DIR, MIN_PROB, SAMPLE_RATE, iter_batches, load_config, ort_session,
                    read_manifest, read_protocol, split_paths, write_manifest)

from utils.evaluation import compute_eer

CLIPS = (2, 4, 6, 8, 10, 14)


def simulate_mic(x, rng):
    n = int(rng.uniform(0.2, 0.7) * SAMPLE_RATE)
    tail = rng.standard_normal(n) * np.exp(-6.9 * np.arange(n) / n)
    tail *= np.sqrt(10 ** (-rng.uniform(0, 15) / 10) / np.sum(tail ** 2))
    tail[0] = 1.0
    y = fftconvolve(x, tail)[:len(x)]
    y = sosfilt(butter(2, rng.uniform(60, 250), 'high', fs=SAMPLE_RATE, output='sos'), y)
    if rng.random() < 0.5:
        y = sosfilt(butter(4, rng.uniform(5000, 7800), 'low', fs=SAMPLE_RATE, output='sos'), y)
    noise = np.fft.rfft(rng.standard_normal(len(x)))
    noise = np.fft.irfft(noise / np.maximum(np.arange(len(noise)), 50) ** rng.uniform(0, 1), len(x))
    gain = np.sqrt(np.mean(y ** 2) / np.mean(noise ** 2)) * 10 ** (-rng.uniform(10, 35) / 20)
    return (y + gain * noise).astype(np.float32)


def fit(z, labels):
    w = np.where(labels == 1, 0.5 / (labels == 1).sum(), 0.5 / (labels == 0).sum())
    best = None
    for clip in CLIPS:
        x = np.stack([np.clip(z, -clip, clip), np.ones(len(z))], 1)
        t = np.zeros(2)
        for _ in range(100):
            p = 1 / (1 + np.exp(-x @ t))
            g = x.T @ (w * (p - labels)) + 1e-4 * t
            h = (x * (w * p * (1 - p))[:, None]).T @ x + 1e-4 * np.eye(2)
            step = np.linalg.solve(h, g)
            t -= np.clip(step, -1, 1)
            if np.abs(step).max() < 1e-8:
                break
        p = np.clip(1 / (1 + np.exp(-x @ t)), 1e-9, 1 - 1e-9)
        loss = -np.sum(w * np.where(labels == 1, np.log(p), np.log(1 - p)))
        if best is None or loss < best[0] - 1e-6:
            best = (loss, {'a': float(max(t[0], 1e-6)), 'b': float(t[1]), 'clip': clip})
    return best[1]


def apply(c, z):
    return 1 / (1 + np.exp(-(c['a'] * np.clip(z, -c['clip'], c['clip']) + c['b'])))


def report(name, p, labels, confidence):
    parts = []
    for label, text in ((1, 'real'), (0, 'fake')):
        q = p[labels == label]
        parts.append(f'{text}: real {np.mean(q >= confidence) * 100:.0f}% / uncertain {np.mean((q > 1 - confidence) & (q < confidence)) * 100:.0f}% / synthetic {np.mean(q <= 1 - confidence) * 100:.0f}%')
    print(f'    {name:24s} ' + ' | '.join(parts))


def main():
    p = argparse.ArgumentParser(description='Fit score calibration for clean files and for simulated microphone recordings.')
    p.add_argument('--config', default=str(DEFAULT_CONFIG))
    p.add_argument('--models-dir', default=str(DEFAULT_MODELS_DIR))
    p.add_argument('--real', type=int, default=500)
    p.add_argument('--fake', type=int, default=1000)
    p.add_argument('--mic-copies', type=int, default=2, help='Simulated microphone versions per file')
    p.add_argument('--confidence', type=float, default=0.9, help='Only used for the printed report')
    p.add_argument('--batch-size', type=int, default=25)
    args = p.parse_args()

    config = load_config(args.config)
    manifest = read_manifest(args.models_dir)
    if manifest is None:
        sys.exit(f'No manifest.json in {args.models_dir}; run export_onnx.py first')
    proto, audio_dir = split_paths(config['database_path'], 'eval', config.get('track', 'LA'))
    keys, labels = read_protocol(proto)
    rng = np.random.default_rng(0)
    idx = np.concatenate([rng.choice(np.where(labels == 1)[0], args.real, replace=False),
                          rng.choice(np.where(labels == 0)[0], args.fake, replace=False)])
    rng.shuffle(idx)
    keys, y = [keys[i] for i in idx], labels[idx]

    singles = {m['students'][0]: ort_session(Path(args.models_dir) / m['onnx']) for m in manifest['models'] if len(m['students']) == 1}
    logp = {k: [[] for _ in range(1 + args.mic_copies)] for k in singles}
    for i, (_, batch) in enumerate(iter_batches(keys, audio_dir, args.batch_size)):
        versions = [batch] + [np.stack([simulate_mic(x, rng) for x in batch]) for _ in range(args.mic_copies)]
        for k, s in singles.items():
            for v, x in enumerate(versions):
                logp[k][v].append(s.run(['logits'], {'audio': x})[0])
        if i % 10 == 0:
            print(f'  {min((i + 1) * args.batch_size, len(keys))}/{len(keys)}', flush=True)
    logp = {k: np.stack([np.concatenate(v) for v in vs]) for k, vs in logp.items()}

    half = len(y) // 2
    for m in manifest['models']:
        w = m.get('ens_weight') or [1.0]
        probs = sum(wi * np.exp(logp[k].astype(np.float64)) for wi, k in zip(w, m['students']))
        lp = np.log(np.maximum(probs, MIN_PROB))
        z = lp[..., 1] - lp[..., 0]
        clean, mic = z[0], z[1:]
        eer = lambda s, l: float(compute_eer(s[l == 1], s[l == 0])[0]) * 100
        tile = lambda l: np.tile(l, args.mic_copies)
        m['calibration'] = {'clean': fit(clean[:half], y[:half]), 'mic': fit(mic[:, :half].ravel(), tile(y[:half]))}
        m['eval_eer'] = round(eer(clean, y), 2)
        m['mic_eer'] = round(eer(mic.ravel(), tile(y)), 2)
        m['calibrated_on'] = f'eval ({half} files, clean + {args.mic_copies} simulated mic versions)'
        print(f'{m["id"]}: EER clean {m["eval_eer"]:.1f}%, simulated mic {m["mic_eer"]:.1f}% | {m["calibration"]}')
        print(f'  held-out files, "likely" needs {args.confidence:.0%}:')
        report('clean, clean setting', apply(m['calibration']['clean'], clean[half:]), y[half:], args.confidence)
        report('clean, mic setting', apply(m['calibration']['mic'], clean[half:]), y[half:], args.confidence)
        report('sim. mic, mic setting', apply(m['calibration']['mic'], mic[:, half:].ravel()), tile(y[half:]), args.confidence)
    write_manifest(args.models_dir, manifest)
    print('Updated manifest.json')


if __name__ == '__main__':
    main()
