// ###
const PATHS = {
  listen: '<rect x="9" y="3" width="6" height="11" rx="3"/><path d="M5 11a7 7 0 0 0 14 0M12 18v3"/>',
  call: '<path d="M5 4h4l2 5-2.5 1.5a11 11 0 0 0 5 5L15 13l5 2v4a2 2 0 0 1-2 2A15 15 0 0 1 3 6a2 2 0 0 1 2-2"/>',
  history: '<path d="M4 20v-9M9.3 20V6M14.6 20v-8M20 20V4"/>',
  settings: '<path d="M4 7h9M19 7h1M4 17h1M11 17h9"/><circle cx="16" cy="7" r="2.5"/><circle cx="8" cy="17" r="2.5"/>',
  about: '<circle cx="12" cy="12" r="9"/><path d="M12 11v5M12 8v.01"/>',
  stop: '<rect x="6" y="6" width="12" height="12" rx="1"/>',
  file: '<path d="M14 3H7a1 1 0 0 0-1 1v16a1 1 0 0 0 1 1h10a1 1 0 0 0 1-1V7zM14 3v4h4M9.5 16v-2M12 17v-5M14.5 16v-2"/>',
  arrow: '<path d="M6 18 18 6M8 6h10v10"/>',
  trash: '<path d="M4 7h16M9 7V4h6v3M6 7l1 13h10l1-13"/>',
  link: '<path d="M10 14a4 4 0 0 0 6 0l3-3a4 4 0 0 0-6-6l-1 1M14 10a4 4 0 0 0-6 0l-3 3a4 4 0 0 0 6 6l1-1"/>',
  share: '<path d="M12 15V3M8 7l4-4 4 4M5 12v8h14v-8"/>',
  digital: '<rect x="3" y="5" width="18" height="12" rx="1"/><path d="M8 21h8M12 17v4"/>',
};

export function icon(name) {
  const el = document.createElement('span');
  el.className = 'icon';
  el.setAttribute('aria-hidden', 'true');
  el.innerHTML = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round">${PATHS[name]}</svg>`;
  return el;
}

function column(x, y, w, c) {
  const r = w / 2;
  const s = w * 0.68;
  const dy = r - Math.sqrt(r * r - (s - r) * (s - r));
  return `<path d="M${x} 222V${y + r}a${r} ${r} 0 0 1 ${w} 0V222z" fill="var(--${c})"/><path d="M${x + s} 222V${y + dy}A${r} ${r} 0 0 1 ${x + w} ${y + r}V222z" fill="var(--shade)"/>`;
}

const FLOOR = '<path d="M0 200h320v40H0z" fill="var(--floor)"/>';
const sun = (x, y, r) => `<circle cx="${x}" cy="${y}" r="${r}" fill="var(--sun)"/>`;

const ARTS = {
  call: `${sun(160, 108, 80)}${FLOOR}${column(36, 62, 92, 'slate')}${column(192, 62, 92, 'primary')}<path d="M140 128q20-22 40 0M140 148q20-22 40 0" fill="none" stroke="var(--ink-2)" stroke-width="3" stroke-linecap="round"/>`,
  history: `${sun(232, 84, 58)}${FLOOR}${column(34, 130, 44, 'sand')}${column(86, 74, 44, 'primary')}${column(138, 102, 44, 'slate')}${column(190, 44, 44, 'primary')}${column(242, 118, 44, 'sand')}`,
  empty: `${sun(160, 100, 72)}${FLOOR}${column(126, 68, 68, 'primary')}`,
  phone: `${sun(230, 88, 62)}${FLOOR}<rect x="100" y="30" width="120" height="192" rx="16" fill="var(--slate)"/><rect x="109" y="40" width="102" height="172" rx="8" fill="var(--bg)"/><g transform="translate(0 -14)">${column(124, 146, 20, 'primary')}${column(150, 104, 20, 'sand')}${column(176, 128, 20, 'slate')}</g>`,
  hint: `${sun(160, 100, 74)}${FLOOR}${column(80, 58, 68, 'primary')}${column(172, 126, 68, 'sand')}`,
  private: `${sun(160, 92, 62)}${FLOOR}<path d="M72 222V120a88 88 0 0 1 176 0v102h-34V120a54 54 0 0 0-108 0v102z" fill="var(--slate)"/>${column(136, 132, 48, 'primary')}`,
};

export function art(name) {
  const el = document.createElement('span');
  el.className = 'art';
  el.setAttribute('aria-hidden', 'true');
  el.innerHTML = `<svg viewBox="0 0 320 240" preserveAspectRatio="xMidYMax slice">${ARTS[name]}</svg>`;
  return el;
}
