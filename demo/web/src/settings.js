// ###
const KEY = 'aas-demo-settings';

export const DEFAULTS = {
  // ###
  theme: 'auto',
  listenMode: 'early',
  fixedSec: 8,
  minSec: 8,
  maxSec: 15,
  // ###
  confidence: 0.9,
  modelId: null,
  backend: 'wasm',
  browserResample: true,
  analysisQuality: false,
};

let current = load();
const listeners = new Set();

function load() {
  try {
    return { ...DEFAULTS, ...JSON.parse(localStorage.getItem(KEY) || '{}') };
  } catch {
    return { ...DEFAULTS };
  }
}

export function settings() {
  return current;
}

export function updateSettings(patch) {
  current = { ...current, ...patch };
  localStorage.setItem(KEY, JSON.stringify(current));
  for (const fn of listeners) fn(current, patch);
}

export function onSettings(fn) {
  listeners.add(fn);
  return () => listeners.delete(fn);
}

export const config = {
  signalUrl: (import.meta.env.VITE_SIGNAL_URL || '').replace(/\/$/, ''),
  shortcutUrl: import.meta.env.VITE_SHORTCUT_URL || '',
};
