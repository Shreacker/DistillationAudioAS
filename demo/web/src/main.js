// ###
import './style.css';
import { registerSW } from 'virtual:pwa-register';
import { inference } from './infer/client.js';
import { settings } from './settings.js';
import { createListenView } from './modes/listen.js';
import { createCallView } from './modes/call.js';
import { createHistoryView } from './views/history.js';
import { createSettingsView } from './views/settings.js';
import { createAboutView } from './views/about.js';
import { loadEruda } from './debug.js';
import { h } from './ui/dom.js';
import { icon } from './ui/icons.js';
import { startTheme } from './ui/theme.js';

const params = new URLSearchParams(location.search);
const autoListen = params.get('listen') === '1';
const len = Number(params.get('len'));
const room = /^[a-z0-9]{4,32}$/.test(params.get('room') || '') ? params.get('room') : null;
if (params.has('listen') || params.has('len')) {
  params.delete('listen');
  params.delete('len');
  const q = params.toString();
  history.replaceState(null, '', `${location.pathname}${q ? `?${q}` : ''}${autoListen ? '#listen' : location.hash}`);
}

// ###
const themeToggle = startTheme();
loadEruda();
if (navigator.storage && navigator.storage.persist) navigator.storage.persist().catch(() => {});
registerSW({ immediate: true });

const s = settings();
inference.start({ backend: s.backend, modelId: s.modelId }).catch(() => {});

const views = {
  listen: createListenView(),
  call: createCallView({ room }),
  history: createHistoryView(),
  settings: createSettingsView(),
  about: createAboutView(),
};
const titles = { listen: 'Listen', call: 'Call', history: 'History', settings: 'Settings', about: 'About' };

const nav = h('nav', { class: 'nav', 'aria-label': 'Main' }, ...Object.keys(views).map((k) => h('a', { href: `#${k}`, 'data-view': k }, icon(k), titles[k])));
document.getElementById('app').replaceChildren(
  // ###
  h('a', { class: 'brand', href: '#listen' }, 'Who Is Helloing?'),
  nav,
  // ###
  themeToggle,
  h('main', {}, ...Object.values(views).map((v) => v.el)),
);

let shown = null;
function route() {
  let k = location.hash.slice(1);
  if (!views[k]) k = room ? 'call' : 'listen';
  for (const [name, v] of Object.entries(views)) v.el.hidden = name !== k;
  nav.querySelectorAll('a').forEach((a) => {
    const on = a.dataset.view === k;
    a.classList.toggle('active', on);
    if (on) a.setAttribute('aria-current', 'page');
    else a.removeAttribute('aria-current');
  });
  if (shown && shown !== k) scrollTo(0, 0);
  shown = k;
  if (views[k].onShow) views[k].onShow();
}
addEventListener('hashchange', route);
route();

if (autoListen) {
  const once = [4, 8, 15].includes(len) ? { mode: 'fixed', fixedSec: len } : null;
  views.listen.start(false, once);
}
