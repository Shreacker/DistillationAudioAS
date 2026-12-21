// ###
import { inference } from '../infer/client.js';
import { synth } from '../infer/synth.js';
import { debugEnabled, debugInfo, onDebug } from '../debug.js';
import { settings, updateSettings } from '../settings.js';
import { button, h, section } from '../ui/dom.js';

function field(label, control, hint) {
  return h('label', { class: 'field' }, h('span', {}, label), control, hint && h('small', {}, hint));
}

function toggle(label, key, hint) {
  return h('label', { class: 'field switch' }, h('span', {}, label),
    h('input', { type: 'checkbox', role: 'switch', checked: settings()[key], onchange: (e) => updateSettings({ [key]: e.target.checked }) }),
    hint && h('small', {}, hint));
}

function select(options, value, onChange) {
  return h('select', { onchange: (e) => onChange(e.target.value) },
    ...options.map(([v, t]) => h('option', { value: v, selected: String(v) === String(value) }, t)));
}

async function parityCheck(out) {
  out.textContent = 'Running…';
  try {
    const res = await fetch(`${import.meta.env.BASE_URL}debug/reference.json`, { cache: 'no-cache' });
    if (!res.ok) throw new Error('No debug/reference.json (run verify_onnx.py)');
    const ref = await res.json();
    await inference.ready;
    const lines = [];
    for (const [modelId, expected] of Object.entries(ref.expected)) {
      const windows = ref.signals.map((s) => synth(s.kind, s.seed, ref.window));
      const got = await inference.run(windows, modelId);
      let maxDiff = 0;
      ref.signals.forEach((s, i) => {
        const e = expected[s.name].logits;
        maxDiff = Math.max(maxDiff, Math.abs(got[i].logits[0] - e[0]), Math.abs(got[i].logits[1] - e[1]));
      });
      lines.push(`${modelId}: max |diff| ${maxDiff.toExponential(2)} ${maxDiff < 1e-3 ? 'PASS' : 'FAIL'}`);
      out.textContent = lines.join('\n');
    }
  } catch (err) {
    out.textContent = `Error: ${err.message}`;
  }
}

async function benchmark(out) {
  out.textContent = 'Running…';
  try {
    await inference.ready;
    const lines = [];
    for (const m of inference.manifest.models) {
      const r = await inference.bench(m.id, 10);
      lines.push(`${m.id}: ${r.medianMs.toFixed(1)} ms median, ${r.meanMs.toFixed(1)} ms mean (${r.backend}, ${(r.sizeBytes / 1024).toFixed(0)} KiB, load ${r.loadMs.toFixed(0)} ms)`);
      out.textContent = lines.join('\n');
    }
  } catch (err) {
    out.textContent = `Error: ${err.message}`;
  }
}

export function createSettingsView() {
  const s = settings();
  const info = h('pre', { class: 'info' });
  const benchOut = h('pre', { class: 'info' });
  const parityOut = h('pre', { class: 'info' });
  const modelSlot = h('div');

  const el = h('section', { class: 'view settings' },
    section(false, h('div', { class: 'grid' },
      h('div', { class: 'copy span-12' }, h('div', { class: 'eyebrow' }, 'Settings'), h('h1', {}, 'Make it yours'))),
    h('div', { class: 'grid pair', style: 'margin-top:48px' },
      h('div', { class: 'group' }, h('h2', {}, 'Listening'),
        field('Length', select([['early', 'Automatic'], ['4', '4 seconds'], ['8', '8 seconds'], ['15', '15 seconds']], s.listenMode === 'early' ? 'early' : s.fixedSec, (v) => {
          updateSettings(v === 'early' ? { listenMode: 'early' } : { listenMode: 'fixed', fixedSec: Number(v) });
        }), 'Automatic stops once it is sure, within 15 seconds.'),
        field('Certainty', select([['0.8', '80%'], ['0.9', '90%'], ['0.95', '95%']], s.confidence, (v) => updateSettings({ confidence: Number(v) })),
          'Below this, the answer is “Uncertain”.')),
      // ###
      h('div', { class: 'group' }, h('h2', {}, 'Calls'),
        toggle('Pure call audio', 'analysisQuality', 'No echo or noise removal. Earphones on both sides.')))),
    section(true, h('div', { class: 'grid' }, h('div', { class: 'span-12' },
      h('details', {}, h('summary', {}, 'Model'), h('div', { class: 'stack' }, modelSlot,
        toggle('Browser resampling', 'browserResample', 'Off: resample to 16 kHz in the app.'))),
      h('details', {}, h('summary', {}, 'Tests'), h('div', { class: 'stack' },
        h('div', { class: 'row' },
          button('Benchmark', { onclick: () => benchmark(benchOut) }),
          button('Parity check', { onclick: () => parityCheck(parityOut) })),
        benchOut, parityOut)),
      h('details', {}, h('summary', {}, 'Diagnostics'), h('div', { class: 'stack' }, info,
        h('div', { class: 'row' }, button(debugEnabled ? 'Turn off debug console' : 'Turn on debug console', { href: `?debug=${debugEnabled ? 0 : 1}#settings` }))))))));

  function renderModel() {
    const i = inference.info || {};
    const models = (inference.manifest && inference.manifest.models) || [];
    const backend = field('Runs on', select([['wasm', 'CPU'], ['webgpu', 'GPU (29 MB download)']], settings().backend, (v) => {
      updateSettings({ backend: v });
      inference.start({ backend: v, modelId: settings().modelId }).catch(() => {});
    }));
    if (i.status === 'loading') modelSlot.replaceChildren(h('div', { class: 'stack', 'aria-label': 'Loading' }, h('span', { class: 'skeleton control' }), h('span', { class: 'skeleton control' })));
    else if (!models.length) modelSlot.replaceChildren(h('div', { class: 'stack' }, h('p', {}, i.error || 'No model.'), backend));
    else {
      modelSlot.replaceChildren(h('div', { class: 'stack' },
        field('Model', select(models.map((m) => [m.id, `${m.id}${Number.isFinite(m.eval_eer) ? ` · ${m.eval_eer.toFixed(1)}% EER` : ''}`]), i.modelId, async (v) => {
          updateSettings({ modelId: v });
          await inference.select(v).catch(() => {});
        })), backend));
    }
  }

  onDebug((d) => {
    const i = inference.info || {};
    info.textContent = [
      `status: ${i.status || '–'}${i.error ? ` (${i.error})` : ''}`,
      `model: ${i.modelId || '–'}`,
      `backend: ${i.backend || '–'} · threads ${i.threads || '–'} · cross-origin isolated ${i.isolated}`,
      `load ${i.loadMs ? i.loadMs.toFixed(0) : '–'} ms · warm-up ${i.warmupMs ? i.warmupMs.toFixed(0) : '–'} ms`,
      `last capture rate: ${d.captureRate || '–'} Hz`,
      `last window: ${d.lastWindowMs ?? '–'} ms · score ${d.lastScore !== undefined && d.lastScore !== null ? d.lastScore.toFixed(3) : '–'}`,
    ].join('\n');
  });
  inference.onChange(() => {
    renderModel();
    debugInfo({});
  });
  renderModel();

  return { el };
}
