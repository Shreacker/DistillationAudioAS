// ###
let ort = null;
let manifest = null;
let backend = 'wasm';
let queue = Promise.resolve();
const sessions = new Map();
const BASE = new URL(import.meta.env.BASE_URL, self.location.origin);
const BATCH = 8;

function hex(buf) {
  return Array.from(new Uint8Array(buf), (b) => b.toString(16).padStart(2, '0')).join('');
}

async function pickBackend(requested) {
  if (requested === 'webgpu' && self.navigator.gpu) {
    try {
      if (await self.navigator.gpu.requestAdapter()) return 'webgpu';
    } catch {}
  }
  return 'wasm';
}

async function loadOrt(kind) {
  ort = kind === 'webgpu' ? await import('onnxruntime-web') : await import('onnxruntime-web/wasm');
  ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.max(1, Math.min(4, (self.navigator.hardwareConcurrency || 2) - 1)) : 1;
  ort.env.wasm.proxy = false;
}

async function loadManifest() {
  const res = await fetch(new URL('models/manifest.json', BASE), { cache: 'no-cache' });
  if (!res.ok) throw new Error(`No model manifest (HTTP ${res.status}). Run the export scripts first.`);
  return res.json();
}

async function loadBytes(entry) {
  const res = await fetch(new URL(`models/${entry.onnx}`, BASE));
  if (!res.ok) throw new Error(`Model ${entry.onnx} not found (HTTP ${res.status})`);
  const buf = await res.arrayBuffer();
  if (entry.sha256 && self.crypto && self.crypto.subtle) {
    const digest = hex(await self.crypto.subtle.digest('SHA-256', buf));
    if (digest !== entry.sha256) throw new Error(`Model ${entry.onnx} failed the integrity check`);
  }
  return new Uint8Array(buf);
}

async function runSession(session, data, n) {
  const W = manifest.window;
  const logits = new Float32Array(n * 2);
  const scores = new Float32Array(n);
  for (let i = 0; i < n; i += BATCH) {
    const m = Math.min(BATCH, n - i);
    const input = new ort.Tensor('float32', data.subarray(i * W, (i + m) * W), [m, W]);
    const out = await session.run({ audio: input });
    logits.set(out.logits.data, i * 2);
    scores.set(out.score.data, i);
    input.dispose && input.dispose();
  }
  return { logits, scores };
}

async function getSession(id) {
  if (sessions.has(id)) return sessions.get(id);
  const entry = manifest.models.find((m) => m.id === id);
  if (!entry) throw new Error(`Unknown model ${id}`);
  const t0 = performance.now();
  const bytes = await loadBytes(entry);
  const session = await ort.InferenceSession.create(bytes, {
    executionProviders: backend === 'webgpu' ? ['webgpu', 'wasm'] : ['wasm'],
    graphOptimizationLevel: 'all',
  });
  const loadMs = performance.now() - t0;
  const t1 = performance.now();
  await runSession(session, new Float32Array(manifest.window), 1);
  const rec = { session, entry, loadMs, warmupMs: performance.now() - t1 };
  sessions.set(id, rec);
  return rec;
}

const handlers = {
  async init({ backend: requested, modelId }) {
    backend = await pickBackend(requested);
    await loadOrt(backend);
    manifest = await loadManifest();
    const id = manifest.models.some((m) => m.id === modelId) ? modelId : manifest.default;
    const rec = await getSession(id);
    return {
      manifest,
      modelId: id,
      backend,
      threads: ort.env.wasm.numThreads,
      isolated: self.crossOriginIsolated,
      loadMs: rec.loadMs,
      warmupMs: rec.warmupMs,
    };
  },

  async select({ modelId }) {
    const rec = await getSession(modelId);
    return { modelId, loadMs: rec.loadMs, warmupMs: rec.warmupMs };
  },

  async run({ modelId, data, n }) {
    const rec = await getSession(modelId);
    const t0 = performance.now();
    const { logits, scores } = await runSession(rec.session, data, n);
    return { logits, scores, ms: performance.now() - t0 };
  },

  async bench({ modelId, reps }) {
    const rec = await getSession(modelId);
    const data = new Float32Array(manifest.window);
    for (let i = 0; i < data.length; i++) data[i] = Math.sin(i / 7) * 0.2;
    const times = [];
    for (let r = 0; r < reps; r++) {
      const t0 = performance.now();
      await runSession(rec.session, data, 1);
      times.push(performance.now() - t0);
    }
    times.sort((a, b) => a - b);
    return {
      modelId,
      backend,
      meanMs: times.reduce((a, b) => a + b, 0) / times.length,
      medianMs: times[Math.floor(times.length / 2)],
      loadMs: rec.loadMs,
      sizeBytes: rec.entry.size_bytes,
    };
  },
};

self.onmessage = (e) => {
  const { id, type, ...args } = e.data;
  queue = queue.then(async () => {
    try {
      const result = await handlers[type](args);
      const transfer = result && result.logits ? [result.logits.buffer, result.scores.buffer] : [];
      self.postMessage({ id, ok: true, result }, transfer);
    } catch (err) {
      self.postMessage({ id, ok: false, error: String((err && err.message) || err) });
    }
  });
};
