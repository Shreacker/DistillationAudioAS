// ###
export const sigmoid = (z) => 1 / (1 + Math.exp(-z));

// ###
export function windowLogit(model, score, logits, source = 'mic') {
  const c = model && model.calibration && model.calibration[source];
  if (c && Number.isFinite(c.a) && Number.isFinite(c.b)) return c.a * Math.max(-c.clip, Math.min(c.clip, score)) + c.b;
  return logits[1] - logits[0];
}

export function classify(p, margin) {
  if (p >= 0.5 + margin) return 'real';
  if (p <= 0.5 - margin) return 'synthetic';
  return 'uncertain';
}

export function scored(windows) {
  return windows.filter((w) => !w.silent && Number.isFinite(w.z));
}

function meanZ(ws) {
  return ws.reduce((a, w) => a + w.z, 0) / ws.length;
}

export function rolling(windows, k = 3) {
  const s = scored(windows).slice(-k);
  return s.length ? sigmoid(meanZ(s)) : null;
}

export function overall(windows) {
  const s = scored(windows);
  return s.length ? sigmoid(meanZ(s)) : null;
}

export function listenStop(windows, elapsedSec, opts) {
  if (opts.mode === 'fixed') {
    return elapsedSec >= opts.fixedSec ? { done: true, reason: 'fixed' } : { done: false };
  }
  const s = scored(windows);
  if (elapsedSec >= opts.minSec && s.length >= opts.agree) {
    const last = s.slice(-opts.agree).map((w) => classify(sigmoid(w.z), opts.margin));
    if (last[0] !== 'uncertain' && last.every((c) => c === last[0])) return { done: true, reason: 'agreement' };
  }
  if (elapsedSec >= opts.maxSec) return { done: true, reason: 'max' };
  return { done: false };
}

export function finalVerdict(windows, { margin, minWindows = 2, last = 0 }) {
  const s = scored(windows);
  if (s.length < minWindows) return { decision: 'insufficient', p: null, windows: s.length };
  const p = last ? rolling(windows, last) : overall(windows);
  return { decision: classify(p, margin), p, windows: last ? Math.min(last, s.length) : s.length };
}

export const LABELS = {
  real: 'Likely real',
  synthetic: 'Likely synthetic',
  uncertain: 'Uncertain',
  insufficient: 'Not enough speech',
};
