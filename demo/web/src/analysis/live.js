// ###
export function rmsDb(x) {
  let s = 0;
  for (let i = 0; i < x.length; i++) s += x[i] * x[i];
  const rms = Math.sqrt(s / Math.max(1, x.length));
  return rms > 0 ? 20 * Math.log10(rms) : -Infinity;
}

// ###
export function dynamicsDb(x, frame = 400) {
  const e = [];
  for (let i = 0; i + frame <= x.length; i += frame) e.push(Math.max(-120, rmsDb(x.subarray(i, i + frame))));
  if (!e.length) return 0;
  e.sort((a, b) => a - b);
  const at = (q) => e[Math.round(q * (e.length - 1))];
  return at(0.95) - at(0.1);
}

export function tile(x, len) {
  const out = new Float32Array(len);
  if (!x.length) return out;
  for (let i = 0; i < len; i += x.length) out.set(x.subarray(0, Math.min(x.length, len - i)), i);
  return out;
}

export class LiveAnalyzer {
  // ###
  constructor({ window = 64600, hop = 32000, sampleRate = 16000, silenceDb = -65, minDynamicsDb = 8, minShortSec = 1 } = {}) {
    this.window = window;
    this.hop = hop;
    this.sampleRate = sampleRate;
    this.silenceDb = silenceDb;
    // ###
    this.minDynamicsDb = minDynamicsDb;
    this.minShort = Math.round(minShortSec * sampleRate);
    this.capacity = window + hop * 4;
    this.ring = new Float32Array(this.capacity);
    this.total = 0;
    this.nextEnd = window;
    this.count = 0;
  }

  get seconds() {
    return this.total / this.sampleRate;
  }

  write(chunk) {
    for (let i = 0; i < chunk.length; i++) this.ring[(this.total + i) % this.capacity] = chunk[i];
    this.total += chunk.length;
  }

  extract(end, len) {
    const out = new Float32Array(len);
    const start = end - len;
    for (let i = 0; i < len; i++) out[i] = this.ring[(start + i) % this.capacity];
    return out;
  }

  make(samples, startSample, endSample, padded = false) {
    const db = rmsDb(samples);
    // ###
    const dynamics = dynamicsDb(samples);
    return {
      index: this.count++,
      startSample,
      endSample,
      start: startSample / this.sampleRate,
      end: endSample / this.sampleRate,
      db,
      // ###
      dynamics,
      silent: db < this.silenceDb || dynamics < this.minDynamicsDb,
      padded,
      samples,
    };
  }

  push(chunk) {
    const out = [];
    for (let i = 0; i < chunk.length; i += this.hop) {
      this.write(chunk.subarray(i, Math.min(chunk.length, i + this.hop)));
      while (this.total >= this.nextEnd) {
        out.push(this.make(this.extract(this.nextEnd, this.window), this.nextEnd - this.window, this.nextEnd));
        this.nextEnd += this.hop;
      }
    }
    return out;
  }

  flush() {
    if (this.count === 0) {
      if (this.total < this.minShort) return null;
      const avail = Math.min(this.total, this.capacity);
      return this.make(tile(this.extract(this.total, avail), this.window), this.total - avail, this.total, true);
    }
    const lastEnd = this.nextEnd - this.hop;
    if (this.total - lastEnd < this.hop / 2) return null;
    return this.make(this.extract(this.total, this.window), this.total - this.window, this.total);
  }
}
