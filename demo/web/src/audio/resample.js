// ###
const TABLE_RES = 512;

function buildKernel(cutoff, half) {
  const n = Math.ceil(half * TABLE_RES) + 2;
  const table = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const d = i / TABLE_RES;
    if (d > half) break;
    const x = 2 * cutoff * d;
    const sinc = x === 0 ? 1 : Math.sin(Math.PI * x) / (Math.PI * x);
    const w = 0.5 + 0.5 * Math.cos(Math.PI * d / half);
    table[i] = 2 * cutoff * sinc * w;
  }
  return table;
}

export class StreamResampler {
  constructor(inRate, outRate = 16000, zeroCrossings = 16) {
    this.inRate = inRate;
    this.outRate = outRate;
    this.ratio = inRate / outRate;
    this.bypass = inRate === outRate;
    const cutoff = 0.5 * Math.min(1, outRate / inRate) * 0.95;
    this.half = zeroCrossings / (2 * cutoff);
    this.table = buildKernel(cutoff, this.half);
    this.buf = new Float32Array(0);
    this.offset = 0;
    this.t = 0;
  }

  kernel(d) {
    const a = Math.abs(d) * TABLE_RES;
    const i = Math.floor(a);
    if (i + 1 >= this.table.length) return 0;
    const f = a - i;
    return this.table[i] * (1 - f) + this.table[i + 1] * f;
  }

  process(input) {
    if (this.bypass) return Float32Array.from(input);
    const buf = new Float32Array(this.buf.length + input.length);
    buf.set(this.buf, 0);
    buf.set(input, this.buf.length);
    const end = this.offset + buf.length;
    const out = [];
    const half = this.half;
    while (Math.floor(this.t + half) < end) {
      const c = this.t;
      const lo = Math.ceil(c - half);
      const hi = Math.floor(c + half);
      let acc = 0;
      for (let k = lo; k <= hi; k++) {
        const i = k - this.offset;
        if (i < 0) continue;
        acc += buf[i] * this.kernel(c - k);
      }
      out.push(acc);
      this.t += this.ratio;
    }
    const keep = Math.max(0, Math.floor(this.t - half) - this.offset);
    this.buf = buf.slice(Math.min(keep, buf.length));
    this.offset += Math.min(keep, buf.length);
    return Float32Array.from(out);
  }

  flush() {
    if (this.bypass) return new Float32Array(0);
    return this.process(new Float32Array(Math.ceil(this.half) + 1));
  }
}

export function resampleBuffer(x, inRate, outRate = 16000) {
  const r = new StreamResampler(inRate, outRate);
  const a = r.process(x);
  const b = r.flush();
  const expected = Math.floor(x.length * outRate / inRate);
  const out = new Float32Array(expected);
  out.set(a.subarray(0, Math.min(a.length, expected)));
  if (a.length < expected) out.set(b.subarray(0, expected - a.length), a.length);
  return out;
}
