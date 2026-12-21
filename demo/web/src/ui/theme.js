// ###
import { onSettings, settings, updateSettings } from '../settings.js';
import { h } from './dom.js';

const media = matchMedia('(prefers-color-scheme: dark)');
const calm = matchMedia('(prefers-reduced-motion: reduce)');
const root = document.documentElement;
const SPREAD_MS = 600;

const toggle = h('button', { class: 'theme-toggle', type: 'button', onclick: spread }, h('span', { 'aria-hidden': 'true' }));
let runs = 0;

function apply() {
  const t = settings().theme;
  const theme = t === 'light' || t === 'dark' ? t : media.matches ? 'dark' : 'light';
  root.dataset.theme = theme;
  document.querySelector('meta[name="theme-color"]').content = theme === 'dark' ? '#1a2226' : '#fefae0';
  const label = `Switch to ${theme === 'dark' ? 'light' : 'dark'} mode`;
  toggle.setAttribute('aria-label', label);
  toggle.title = label;
}

function flip() {
  updateSettings({ theme: root.dataset.theme === 'dark' ? 'light' : 'dark' });
}

async function spread() {
  if (!document.startViewTransition || calm.matches) {
    flip();
    return;
  }
  const run = ++runs;
  const box = toggle.getBoundingClientRect();
  const x = box.left + box.width / 2;
  const y = box.top + box.height / 2;
  const radius = Math.hypot(Math.max(x, innerWidth - x), Math.max(y, innerHeight - y));
  root.classList.add('theme-spread');
  const transition = document.startViewTransition(flip);
  try {
    await transition.ready;
    root.animate(
      { clipPath: [`circle(0px at ${x}px ${y}px)`, `circle(${radius}px at ${x}px ${y}px)`] },
      { duration: SPREAD_MS, easing: 'ease-in-out', fill: 'both', pseudoElement: '::view-transition-new(root)' },
    );
  } catch {}
  await transition.finished.catch(() => {});
  if (run === runs) root.classList.remove('theme-spread');
}

export function startTheme() {
  apply();
  media.addEventListener('change', apply);
  onSettings(apply);
  return toggle;
}
