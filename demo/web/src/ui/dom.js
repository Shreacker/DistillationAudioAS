// ###
import { classify, LABELS, sigmoid } from '../analysis/verdict.js';
import { settings } from '../settings.js';
import { art, icon } from './icons.js';

export function h(tag, attrs = {}, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k.startsWith('on') && typeof v === 'function') el.addEventListener(k.slice(2).toLowerCase(), v);
    else if (k === 'class') el.className = v;
    else if (k in el && typeof v !== 'string') el[k] = v;
    else el.setAttribute(k, v === true ? '' : v);
  }
  for (const c of children.flat()) {
    if (c === null || c === undefined || c === false) continue;
    el.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return el;
}

export function button(label, { variant = 'secondary', icon: name, ...attrs } = {}) {
  const tag = attrs.href ? 'a' : 'button';
  return h(tag, { type: tag === 'button' ? 'button' : null, ...attrs, class: `button ${variant}` }, name && icon(name), h('span', {}, label));
}

export function section(alt, ...children) {
  return h('div', { class: `section${alt ? ' alt' : ''}` }, ...children);
}

export function mark(decision) {
  return h('span', { class: `mark ${decision}`, 'aria-hidden': 'true' }, h('i'));
}

export function emptyState(name, text, label, attrs) {
  return h('div', { class: 'empty' }, art(name), h('p', {}, text), button(label, { variant: 'primary', ...attrs }));
}

export function copyButton(label, text, variant = 'secondary') {
  const b = button(label, {
    variant,
    icon: 'link',
    onclick: async () => {
      try {
        await navigator.clipboard.writeText(text);
        b.lastChild.textContent = 'Copied';
        setTimeout(() => {
          b.lastChild.textContent = label;
        }, 2000);
      } catch {}
    },
  });
  return b;
}

const IDLE = [34, 52, 44, 72, 58, 88, 66, 96, 74, 60, 82, 48, 64, 38];
const HEIGHTS = { real: 96, uncertain: 60, synthetic: 96, silent: 14 };
const NAMES = { real: 'real', uncertain: 'unsure', synthetic: 'synthetic', silent: 'no speech' };

export function windowDecision(w) {
  return w.silent || !Number.isFinite(w.z) ? 'silent' : classify(sigmoid(w.z), settings().confidence - 0.5);
}

function counts(decisions) {
  return Object.keys(NAMES).map((k) => [k, decisions.filter((d) => d === k).length]).filter(([, n]) => n);
}

export function legend(windows) {
  return h('ul', { class: 'legend' }, ...counts(windows.map(windowDecision)).map(([k, n]) => h('li', {}, mark(k), h('span', { class: 'mono' }, n), NAMES[k])));
}

export function createStage() {
  const columns = h('div', { class: 'columns' });
  const el = h('div', { class: 'stage', role: 'img' }, columns);
  let levels = [];
  let last = 0;
  let pending = 0;

  function draw(heights, classes = []) {
    while (columns.children.length > heights.length) columns.lastChild.remove();
    while (columns.children.length < heights.length) columns.append(h('div'));
    heights.forEach((v, i) => {
      const c = columns.children[i];
      c.className = `col ${classes[i] || ''}`.trim();
      c.style.setProperty('--h', `${v}%`);
      c.removeAttribute('title');
    });
  }

  function reset(label) {
    el.classList.remove('loading');
    el.querySelectorAll('.qr').forEach((q) => q.remove());
    el.setAttribute('aria-label', label);
    columns.hidden = false;
  }

  const stage = {
    el,
    idle() {
      reset('A row of columns shaped like a sound wave');
      draw(IDLE);
    },
    loading() {
      stage.idle();
      el.classList.add('loading');
      el.setAttribute('aria-label', 'Loading');
    },
    live() {
      reset('Live sound level');
      levels = new Array(IDLE.length).fill(8);
      draw(levels);
    },
    level(p) {
      pending = Math.max(pending, p);
      const now = performance.now();
      if (now - last < 120) return;
      last = now;
      const db = pending > 0 ? 20 * Math.log10(pending) : -100;
      pending = 0;
      levels = [...levels.slice(1), Math.max(8, Math.min(98, (db + 60) * 1.7))];
      draw(levels);
    },
    result(windows) {
      const shown = windows.slice(-32);
      if (!shown.length) return stage.idle();
      const d = shown.map(windowDecision);
      reset(`${d.length} parts: ${counts(d).map(([k, n]) => `${n} ${NAMES[k]}`).join(', ')}`);
      draw(d.map((x) => HEIGHTS[x]), d);
      shown.forEach((w, i) => {
        columns.children[i].title = `${w.start.toFixed(1)} s · ${d[i] === 'silent' ? 'No speech' : LABELS[d[i]]}`;
      });
    },
    cover(node, label) {
      reset(label);
      columns.hidden = true;
      el.append(node);
    },
  };
  stage.idle();
  return stage;
}

const NOTES = {
  real: 'A hint, not proof.',
  synthetic: 'A hint, not proof.',
  uncertain: 'The model can’t tell from this recording.',
  insufficient: 'Move closer, or find a quieter place.',
};

export function verdictText(decision) {
  return [LABELS[decision], NOTES[decision]];
}

export function createHero(stage) {
  const eyebrow = h('div', { class: 'eyebrow' });
  const title = h('h1');
  const lead = h('p', { class: 'lead' });
  const extra = h('div', { hidden: true });
  const actions = h('div', { class: 'row' });
  const el = h('div', { class: 'grid hero' },
    h('div', { class: 'span-7' }, stage.el),
    h('div', { class: 'copy span-5' }, eyebrow, h('div', { class: 'copy', 'aria-live': 'polite' }, title, lead), extra, actions));
  const put = (node, text) => {
    if (node.textContent !== text) node.textContent = text;
  };
  return {
    el,
    eyebrow: (text) => put(eyebrow, text),
    say(text, note = '') {
      put(title, text);
      put(lead, note);
    },
    extra(...nodes) {
      const list = nodes.filter(Boolean);
      extra.hidden = !list.length;
      extra.replaceChildren(...list);
    },
    actions: (...nodes) => actions.replaceChildren(...nodes.filter(Boolean)),
  };
}

export function modal(title, text, build) {
  const dialog = h('dialog', { 'aria-label': title });
  const close = () => dialog.close();
  dialog.append(h('div', { class: 'modal' }, h('h2', {}, title), text && h('p', {}, text), ...build(close)));
  dialog.addEventListener('click', (e) => {
    if (e.target === dialog) close();
  });
  dialog.addEventListener('close', () => dialog.remove());
  document.body.append(dialog);
  dialog.showModal();
  return dialog;
}

export function choice(name, label, hint, onclick) {
  return h('button', { type: 'button', class: 'choice', onclick }, icon(name), h('span', {}, label, h('small', {}, hint)));
}

export function tile(href, name, eyebrow, title) {
  return h('a', { class: 'tile', href }, art(name),
    h('span', { class: 'caption' }, h('span', {}, h('span', { class: 'eyebrow' }, eyebrow), h('h3', {}, title)), icon('arrow')));
}
