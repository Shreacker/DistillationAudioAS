// ###
import { LABELS } from '../analysis/verdict.js';
import { clearHistory, deleteHistory, listHistory, toCSV } from '../storage/db.js';
import { button, emptyState, h, mark, modal, section } from '../ui/dom.js';
import { icon } from '../ui/icons.js';

function download(name, text, type) {
  const url = URL.createObjectURL(new Blob([text], { type }));
  const a = h('a', { href: url, download: name });
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

const MODES = { listen: 'Nearby', file: 'File', call: 'Call' };

function when(ts) {
  return new Date(ts).toLocaleString(undefined, { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' });
}

export function createHistoryView() {
  const actions = h('div', { class: 'row' },
    button('JSON', { onclick: async () => download('voice-check-history.json', JSON.stringify(await listHistory(), null, 2), 'application/json'), 'aria-label': 'Export JSON' }),
    button('CSV', { onclick: async () => download('voice-check-history.csv', toCSV(await listHistory()), 'text/csv'), 'aria-label': 'Export CSV' }),
    button('Clear', {
      variant: 'ghost',
      icon: 'trash',
      onclick: () => modal('Clear everything?', 'This can’t be undone.', (close) => [
        button('Clear history', {
          variant: 'primary',
          onclick: async () => {
            await clearHistory();
            close();
            refresh();
          },
        }),
      ]),
    }));
  const list = h('div', { class: 'span-12' });
  const el = h('section', { class: 'view history' },
    section(false, h('div', { class: 'grid' }, h('div', { class: 'copy span-12' }, h('div', { class: 'eyebrow' }, 'History'), h('h1', {}, 'Past checks'), actions))),
    section(true, h('div', { class: 'grid' }, list)));

  function row(e) {
    const label = LABELS[e.decision] || e.decision;
    return h('li', {}, mark(e.decision),
      h('div', { class: 'text' },
        h('h3', {}, label),
        h('span', { class: 'eyebrow' }, e.fileName ? `${MODES.file} · ${e.fileName}` : MODES[e.mode] || e.mode),
        h('span', { class: 'mono' }, `${when(e.ts)} · ${e.durationSec} s`)),
      h('button', {
        type: 'button',
        class: 'button ghost',
        'aria-label': `Delete ${label}, ${when(e.ts)}`,
        onclick: async () => {
          await deleteHistory(e.id);
          refresh();
        },
      }, icon('trash')));
  }

  async function refresh() {
    if (!list.children.length) {
      list.replaceChildren(h('ul', { class: 'list', 'aria-hidden': 'true' }, ...[1, 2, 3].map(() => h('li', {}, h('div', { class: 'text' }, h('span', { class: 'skeleton' }), h('span', { class: 'skeleton' }))))));
    }
    let entries = [];
    try {
      entries = await listHistory();
    } catch {}
    actions.hidden = !entries.length;
    list.replaceChildren(entries.length
      ? h('ul', { class: 'list' }, ...entries.map(row))
      : emptyState('empty', 'Your checks will appear here.', 'Check a voice', { href: '#listen', icon: 'listen' }));
  }

  return { el, onShow: refresh };
}
