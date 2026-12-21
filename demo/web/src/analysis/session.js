// ###
import { LiveAnalyzer } from './live.js';
import { windowLogit } from './verdict.js';
import { peak } from '../audio/source.js';

export class AnalysisSession {
  // ###
  constructor({ inference, source = 'mic', onWindow = () => {}, onLevel = () => {}, onError = () => {} }) {
    const m = inference.manifest;
    this.inference = inference;
    this.model = inference.model;
    this.modelId = inference.info.modelId;
    this.backend = inference.info.backend;
    this.analyzer = new LiveAnalyzer({ window: m.window, hop: m.hop, sampleRate: m.sample_rate });
    // ###
    this.source = source;
    this.windows = [];
    this.pending = Promise.resolve();
    this.stopped = false;
    this.onWindow = onWindow;
    this.onLevel = onLevel;
    this.onError = onError;
  }

  get seconds() {
    return this.analyzer.seconds;
  }

  feed(samples, raw) {
    if (this.stopped) return;
    this.onLevel(peak(raw || samples));
    for (const w of this.analyzer.push(samples)) this.enqueue(w);
  }

  enqueue(w) {
    this.pending = this.pending.then(async () => {
      if (this.stopped && !w.final) return;
      const { samples, ...meta } = w;
      let rec;
      if (w.silent) {
        rec = { ...meta, score: null, logits: null, z: NaN, ms: 0 };
      } else {
        try {
          const [r] = await this.inference.run([samples], this.modelId);
          // ###
          rec = { ...meta, score: r.score, logits: r.logits, z: windowLogit(this.model, r.score, r.logits, this.source), ms: r.ms };
        } catch (err) {
          this.onError(err);
          return;
        }
      }
      this.windows.push(rec);
      this.onWindow(rec, this.windows);
    });
  }

  async finish({ tail = true } = {}) {
    this.stopped = true;
    if (tail) {
      const w = this.analyzer.flush();
      if (w) this.enqueue({ ...w, final: true });
    }
    await this.pending;
    return this.windows;
  }

  summary() {
    const timed = this.windows.filter((w) => !w.silent);
    return {
      durationSec: Math.round(this.seconds * 10) / 10,
      modelId: this.modelId,
      // ###
      source: this.source,
      backend: this.backend,
      avgLatencyMs: timed.length ? Math.round(timed.reduce((a, w) => a + w.ms, 0) / timed.length) : null,
      windows: this.windows.map((w) => ({
        start: Math.round(w.start * 100) / 100,
        score: w.score,
        z: Number.isFinite(w.z) ? w.z : null,
        silent: w.silent,
        db: Math.round(w.db),
      })),
    };
  }
}
