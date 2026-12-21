// ###
const info = {};
const listeners = new Set();

export const debugEnabled = (() => {
  const q = new URLSearchParams(location.search).get('debug');
  if (q === '1') localStorage.setItem('aas-debug', '1');
  if (q === '0') localStorage.removeItem('aas-debug');
  return localStorage.getItem('aas-debug') === '1';
})();

export function debugInfo(patch) {
  Object.assign(info, patch);
  for (const fn of listeners) fn(info);
}

export function onDebug(fn) {
  listeners.add(fn);
  fn(info);
  return () => listeners.delete(fn);
}

export async function loadEruda() {
  if (!debugEnabled) return;
  const { default: eruda } = await import('eruda');
  eruda.init();
}
