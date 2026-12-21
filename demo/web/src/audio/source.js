// ###
import workletUrl from './capture-worklet.js?url';
import { StreamResampler } from './resample.js';

const TARGET_RATE = 16000;

function withTimeout(promise, ms) {
  return Promise.race([promise, new Promise((resolve) => setTimeout(resolve, ms))]);
}

export class Capture {
  static create({ browserResample = true } = {}) {
    let ctx = null;
    if (browserResample) {
      try {
        ctx = new AudioContext({ sampleRate: TARGET_RATE, latencyHint: 'interactive' });
      } catch {
        ctx = null;
      }
    }
    if (!ctx) ctx = new AudioContext({ latencyHint: 'interactive' });
    const cap = new Capture(ctx);
    cap.resumePromise = ctx.resume().catch(() => {});
    return cap;
  }

  constructor(ctx) {
    this.ctx = ctx;
    this.nodes = [];
    this.resampler = null;
    this.closed = false;
  }

  get sampleRate() {
    return this.ctx.sampleRate;
  }

  async ensureRunning(ms = 1000) {
    if (this.ctx.state !== 'running') await withTimeout(this.ctx.resume().catch(() => {}), ms);
    return this.ctx.state === 'running';
  }

  async attach(stream, onSamples) {
    await this.ctx.audioWorklet.addModule(workletUrl);
    const src = this.ctx.createMediaStreamSource(stream);
    const node = new AudioWorkletNode(this.ctx, 'capture-processor', {
      numberOfInputs: 1,
      numberOfOutputs: 1,
      outputChannelCount: [1],
    });
    const sink = this.ctx.createGain();
    sink.gain.value = 0;
    src.connect(node);
    node.connect(sink);
    sink.connect(this.ctx.destination);
    this.nodes.push(src, node, sink);
    this.node = node;
    this.resampler = this.ctx.sampleRate === TARGET_RATE ? null : new StreamResampler(this.ctx.sampleRate, TARGET_RATE);
    node.port.onmessage = (e) => {
      if (this.closed) return;
      const raw = e.data;
      onSamples(this.resampler ? this.resampler.process(raw) : raw, raw);
    };
  }

  async close() {
    if (this.closed) return;
    this.closed = true;
    if (this.node) this.node.port.postMessage('stop');
    for (const n of this.nodes) {
      try {
        n.disconnect();
      } catch {}
    }
    await this.ctx.close().catch(() => {});
  }
}

export function micConstraints(raw) {
  return {
    audio: {
      echoCancellation: !raw,
      noiseSuppression: !raw,
      autoGainControl: !raw,
      channelCount: 1,
    },
  };
}

export function openMic(raw = true) {
  return navigator.mediaDevices.getUserMedia(micConstraints(raw));
}

export function stopStream(stream) {
  if (stream) stream.getTracks().forEach((t) => t.stop());
}

export function peak(x) {
  let p = 0;
  for (let i = 0; i < x.length; i++) {
    const a = Math.abs(x[i]);
    if (a > p) p = a;
  }
  return p;
}
