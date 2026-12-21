// ###
export class InferenceClient {
  constructor() {
    this.worker = null;
    this.pending = new Map();
    this.nextId = 1;
    this.info = null;
    this.ready = null;
    this.listeners = new Set();
  }

  onChange(fn) {
    this.listeners.add(fn);
    return () => this.listeners.delete(fn);
  }

  emit() {
    for (const fn of this.listeners) fn(this.info);
  }

  call(type, args = {}, transfer = []) {
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.worker.postMessage({ id, type, ...args }, transfer);
    });
  }

  start({ backend, modelId }) {
    if (this.worker) this.worker.terminate();
    for (const p of this.pending.values()) p.reject(new Error('Inference restarted'));
    this.pending.clear();
    this.worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
    this.worker.onmessage = (e) => {
      const p = this.pending.get(e.data.id);
      if (!p) return;
      this.pending.delete(e.data.id);
      e.data.ok ? p.resolve(e.data.result) : p.reject(new Error(e.data.error));
    };
    this.worker.onerror = (e) => {
      for (const p of this.pending.values()) p.reject(new Error(e.message || 'Inference worker failed'));
      this.pending.clear();
    };
    this.info = { status: 'loading' };
    this.emit();
    this.ready = this.call('init', { backend, modelId }).then(
      (r) => {
        this.info = { status: 'ready', ...r };
        this.emit();
        return this.info;
      },
      (err) => {
        this.info = { status: 'error', error: err.message };
        this.emit();
        throw err;
      },
    );
    return this.ready;
  }

  get model() {
    if (!this.info || !this.info.manifest) return null;
    return this.info.manifest.models.find((m) => m.id === this.info.modelId) || null;
  }

  get manifest() {
    return this.info && this.info.manifest;
  }

  async select(modelId) {
    await this.ready;
    const r = await this.call('select', { modelId });
    this.info = { ...this.info, modelId, loadMs: r.loadMs, warmupMs: r.warmupMs };
    this.emit();
    return r;
  }

  async run(windows, modelId) {
    await this.ready;
    const W = this.info.manifest.window;
    const data = new Float32Array(windows.length * W);
    windows.forEach((w, i) => data.set(w, i * W));
    const r = await this.call('run', { modelId: modelId || this.info.modelId, data, n: windows.length }, [data.buffer]);
    return windows.map((_, i) => ({
      score: r.scores[i],
      logits: [r.logits[2 * i], r.logits[2 * i + 1]],
      ms: r.ms / windows.length,
    }));
  }

  async bench(modelId, reps = 10) {
    await this.ready;
    return this.call('bench', { modelId, reps });
  }
}

export const inference = new InferenceClient();
