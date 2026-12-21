// ###
const DB_NAME = 'aas-demo';
const STORE = 'history';
const MAX_ENTRIES = 200;
let dbPromise = null;

function open() {
  if (dbPromise) return dbPromise;
  dbPromise = new Promise((resolve, reject) => {
    const req = indexedDB.open(DB_NAME, 1);
    req.onupgradeneeded = () => {
      const store = req.result.createObjectStore(STORE, { keyPath: 'id' });
      store.createIndex('ts', 'ts');
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
  return dbPromise;
}

function tx(mode, fn) {
  return open().then(
    (db) =>
      new Promise((resolve, reject) => {
        const t = db.transaction(STORE, mode);
        const result = fn(t.objectStore(STORE));
        t.oncomplete = () => resolve(result && 'result' in result ? result.result : result);
        t.onerror = () => reject(t.error);
      }),
  );
}

export async function listHistory() {
  const all = await tx('readonly', (s) => s.getAll());
  return all.sort((a, b) => b.ts - a.ts);
}

export async function addHistory(entry) {
  const id = (crypto.randomUUID && crypto.randomUUID()) || `${Date.now()}-${Math.random().toString(36).slice(2)}`;
  const record = { id, ts: Date.now(), ...entry };
  await tx('readwrite', (s) => s.put(record));
  const all = await listHistory();
  if (all.length > MAX_ENTRIES) {
    const old = all.slice(MAX_ENTRIES);
    await tx('readwrite', (s) => old.forEach((r) => s.delete(r.id)));
  }
  return record;
}

export function deleteHistory(id) {
  return tx('readwrite', (s) => s.delete(id));
}

export function clearHistory() {
  return tx('readwrite', (s) => s.clear());
}

export function toCSV(entries) {
  const head = ['id', 'time', 'mode', 'durationSec', 'modelId', 'backend', 'avgLatencyMs', 'decision', 'overall', 'windowScores'];
  const esc = (v) => {
    const s = v === null || v === undefined ? '' : String(v);
    return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
  };
  const rows = entries.map((e) => [
    e.id,
    new Date(e.ts).toISOString(),
    e.mode,
    e.durationSec,
    e.modelId,
    e.backend,
    e.avgLatencyMs,
    e.decision,
    e.overall,
    (e.windows || []).map((w) => (w.silent ? 'silent' : w.score)).join(' '),
  ].map(esc).join(','));
  return [head.join(','), ...rows].join('\n');
}
