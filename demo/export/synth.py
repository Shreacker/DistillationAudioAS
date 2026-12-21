###
import numpy as np

from common import SAMPLE_RATE, WINDOW

SIGNALS = [
    {'name': 'sine', 'kind': 'sine', 'seed': 0},
    {'name': 'chirp', 'kind': 'chirp', 'seed': 0},
    {'name': 'noise', 'kind': 'noise', 'seed': 12345},
    {'name': 'modulated', 'kind': 'modulated', 'seed': 777},
    {'name': 'silence', 'kind': 'silence', 'seed': 0},
]


def lcg_noise(seed, n, amp):
    out = np.empty(n, dtype=np.float64)
    state = seed & 0xFFFFFFFF
    for i in range(n):
        state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
        out[i] = (state / 4294967296.0 - 0.5) * amp
    return out


def synth(kind, seed, n=WINDOW, sr=SAMPLE_RATE):
    t = np.arange(n, dtype=np.float64) / sr
    if kind == 'sine':
        x = 0.3 * np.sin(2 * np.pi * 220 * t) + 0.2 * np.sin(2 * np.pi * 1375 * t)
    elif kind == 'chirp':
        dur = n / sr
        x = 0.4 * np.sin(2 * np.pi * (100 * t + (4000 - 100) / (2 * dur) * t * t))
    elif kind == 'noise':
        x = lcg_noise(seed, n, 0.2)
    elif kind == 'modulated':
        x = lcg_noise(seed, n, 0.2) * (0.5 + 0.5 * np.sin(2 * np.pi * 4 * t)) + 0.1 * np.sin(2 * np.pi * 300 * t)
    elif kind == 'silence':
        x = np.zeros(n)
    else:
        raise ValueError(kind)
    return x.astype(np.float32)
