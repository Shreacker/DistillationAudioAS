// ###
function lcgNoise(seed, n, amp) {
  const out = new Float64Array(n);
  let state = seed >>> 0;
  for (let i = 0; i < n; i++) {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    out[i] = (state / 4294967296 - 0.5) * amp;
  }
  return out;
}

export function synth(kind, seed, n = 64600, sr = 16000) {
  const x = new Float32Array(n);
  const noise = kind === 'noise' || kind === 'modulated' ? lcgNoise(seed, n, 0.2) : null;
  const dur = n / sr;
  for (let i = 0; i < n; i++) {
    const t = i / sr;
    let v;
    if (kind === 'sine') v = 0.3 * Math.sin(2 * Math.PI * 220 * t) + 0.2 * Math.sin(2 * Math.PI * 1375 * t);
    else if (kind === 'chirp') v = 0.4 * Math.sin(2 * Math.PI * (100 * t + (4000 - 100) / (2 * dur) * t * t));
    else if (kind === 'noise') v = noise[i];
    else if (kind === 'modulated') v = noise[i] * (0.5 + 0.5 * Math.sin(2 * Math.PI * 4 * t)) + 0.1 * Math.sin(2 * Math.PI * 300 * t);
    else if (kind === 'silence') v = 0;
    else throw new Error(`Unknown signal ${kind}`);
    x[i] = v;
  }
  return x;
}
