// ###
import { describe, expect, it } from 'vitest';
// ###
import { dynamicsDb, LiveAnalyzer, tile } from './live.js';
import { classify, finalVerdict, listenStop, rolling, sigmoid, windowLogit } from './verdict.js';
import { resampleBuffer, StreamResampler } from '../audio/resample.js';

const W = 64600;
const H = 32000;

function tone(n, freq, sr, amp = 0.3) {
  const x = new Float32Array(n);
  for (let i = 0; i < n; i++) x[i] = amp * Math.sin(2 * Math.PI * freq * i / sr);
  return x;
}

describe('LiveAnalyzer', () => {
  it('emits the first window at 64600 samples, then every 32000', () => {
    const a = new LiveAnalyzer();
    const ends = [];
    const x = tone(16000 * 10 + 1000, 300, 16000);
    for (let i = 0; i < x.length; i += 128) ends.push(...a.push(x.subarray(i, i + 128)).map((w) => w.endSample));
    expect(ends).toEqual([W, W + H, W + 2 * H, W + 3 * H]);
  });

  it('gives 3 windows by 8.04 s', () => {
    const a = new LiveAnalyzer();
    expect(a.push(tone(W + 2 * H, 300, 16000)).length).toBe(3);
  });

  it('returns window samples that match the input', () => {
    const a = new LiveAnalyzer();
    const x = new Float32Array(W + H + 5000).map((_, i) => (i % 1000) / 1000);
    const ws = a.push(x);
    expect(ws.length).toBe(2);
    expect(Array.from(ws[1].samples.subarray(0, 10))).toEqual(Array.from(x.subarray(H, H + 10)));
    expect(ws[1].samples[W - 1]).toBe(x[W + H - 1]);
  });

  // ###
  it('treats steady noise and tones as no speech, at any volume', () => {
    let seed = 1;
    const noise = new Float32Array(W).map(() => {
      seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
      return (seed / 4294967296 - 0.5) * 0.2;
    });
    expect(dynamicsDb(noise)).toBeLessThan(8);
    expect(new LiveAnalyzer().push(noise)[0].silent).toBe(true);
    expect(new LiveAnalyzer().push(tone(W, 300, 16000))[0].silent).toBe(true);
  });

  it('keeps quiet speech-like audio', () => {
    const x = tone(W, 300, 16000, 0.006).map((v, i) => v * (Math.sin(2 * Math.PI * 3 * i / 16000) > 0 ? 1 : 0.05));
    expect(new LiveAnalyzer().push(x)[0].silent).toBe(false);
  });

  it('marks silent windows', () => {
    const a = new LiveAnalyzer();
    const ws = a.push(new Float32Array(W).fill(0.0001));
    expect(ws[0].silent).toBe(true);
  });

  it('flush tiles short recordings like pad()', () => {
    const a = new LiveAnalyzer();
    const x = tone(20000, 300, 16000);
    a.push(x);
    const w = a.flush();
    expect(w.padded).toBe(true);
    expect(w.samples.length).toBe(W);
    expect(w.samples[20000]).toBe(x[0]);
  });

  it('flush adds a tail window only when at least half a hop is new', () => {
    const a = new LiveAnalyzer();
    a.push(tone(W + 10000, 300, 16000));
    expect(a.flush()).toBeNull();
    const b = new LiveAnalyzer();
    b.push(tone(W + 20000, 300, 16000));
    expect(b.flush().endSample).toBe(W + 20000);
  });

  it('tile repeats the signal', () => {
    expect(Array.from(tile(Float32Array.from([1, 2, 3]), 7))).toEqual([1, 2, 3, 1, 2, 3, 1]);
  });
});

describe('verdict', () => {
  // ###
  const model = { calibration: { mic: { a: 2, b: -1, clip: 4 }, clean: { a: 3, b: 0, clip: 10 } } };
  const w = (z, silent = false) => ({ z, silent });

  it('uses calibration when present, logit difference otherwise', () => {
    // ###
    expect(windowLogit(model, 3, [0, 0])).toBe(5);
    expect(windowLogit(model, 100, [0, 0])).toBe(7);
    expect(windowLogit(model, -100, [0, 0])).toBe(-9);
    expect(windowLogit(model, 3, [0, 0], 'clean')).toBe(9);
    expect(windowLogit({}, 3, [1, 4])).toBe(3);
  });

  it('classifies with the uncertainty margin', () => {
    expect(classify(0.9, 0.15)).toBe('real');
    expect(classify(0.1, 0.15)).toBe('synthetic');
    expect(classify(0.6, 0.15)).toBe('uncertain');
  });

  it('rolling ignores silent windows', () => {
    expect(rolling([w(5), w(-100, true), w(5)])).toBeCloseTo(sigmoid(5));
  });

  const opts = { mode: 'early', minSec: 8, maxSec: 15, agree: 3, margin: 0.15 };

  it('stops early when 3 windows agree at 8 s', () => {
    expect(listenStop([w(3), w(3), w(3)], 8.04, opts).done).toBe(true);
    expect(listenStop([w(3), w(3), w(3)], 7.9, opts).done).toBe(false);
    expect(listenStop([w(3), w(-3), w(3)], 8.04, opts).done).toBe(false);
    expect(listenStop([w(0.1), w(0.1), w(0.1)], 8.04, opts).done).toBe(false);
  });

  it('stops at the maximum length', () => {
    expect(listenStop([w(3), w(-3)], 15, opts)).toEqual({ done: true, reason: 'max' });
  });

  it('fixed mode stops at the chosen length', () => {
    expect(listenStop([], 3.9, { mode: 'fixed', fixedSec: 4 }).done).toBe(false);
    expect(listenStop([], 4, { mode: 'fixed', fixedSec: 4 }).done).toBe(true);
  });

  it('reports not enough speech', () => {
    expect(finalVerdict([w(3), w(0, true)], { margin: 0.15 }).decision).toBe('insufficient');
    expect(finalVerdict([w(3), w(3)], { margin: 0.15 }).decision).toBe('real');
  });

  it('uses only the last windows after an early stop', () => {
    const ws = [w(8), w(-3), w(-3), w(-3)];
    expect(finalVerdict(ws, { margin: 0.15 }).decision).toBe('uncertain');
    expect(finalVerdict(ws, { margin: 0.15, last: 3 })).toMatchObject({ decision: 'synthetic', windows: 3 });
  });
});

describe('resampler', () => {
  it('produces the right length', () => {
    expect(resampleBuffer(new Float32Array(48000), 48000).length).toBe(16000);
    expect(resampleBuffer(new Float32Array(44100), 44100).length).toBe(16000);
  });

  it('keeps an in-band tone', () => {
    const y = resampleBuffer(tone(48000, 1000, 48000), 48000);
    const ref = tone(16000, 1000, 16000);
    let err = 0;
    for (let i = 200; i < 15800; i++) err = Math.max(err, Math.abs(y[i] - ref[i]));
    expect(err).toBeLessThan(0.01);
  });

  it('removes a tone above 8 kHz', () => {
    const y = resampleBuffer(tone(48000, 12000, 48000), 48000);
    let peak = 0;
    for (let i = 200; i < 15800; i++) peak = Math.max(peak, Math.abs(y[i]));
    expect(peak).toBeLessThan(0.01);
  });

  it('streaming in chunks matches one-shot', () => {
    const x = tone(48000, 700, 48000);
    const r = new StreamResampler(48000);
    const parts = [];
    for (let i = 0; i < x.length; i += 2048) parts.push(...r.process(x.subarray(i, i + 2048)));
    const one = new StreamResampler(48000).process(x);
    expect(parts.length).toBe(one.length);
    for (let i = 0; i < one.length; i += 97) expect(parts[i]).toBeCloseTo(one[i], 5);
  });
});
