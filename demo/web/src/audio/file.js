// ###
const RATE = 16000;

export async function decodeFile(file, maxSec = 60) {
  const ctx = new OfflineAudioContext(1, 1, RATE);
  const buf = await ctx.decodeAudioData(await file.arrayBuffer());
  const n = Math.min(buf.length, maxSec * RATE);
  const out = new Float32Array(n);
  for (let c = 0; c < buf.numberOfChannels; c++) {
    const ch = buf.getChannelData(c);
    for (let i = 0; i < n; i++) out[i] += ch[i] / buf.numberOfChannels;
  }
  return { samples: out, truncated: buf.length > n };
}
