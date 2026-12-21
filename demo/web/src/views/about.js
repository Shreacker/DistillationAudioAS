// ###
import QRCode from 'qrcode';
import { config } from '../settings.js';
import { button, copyButton, h, section } from '../ui/dom.js';
import { art } from '../ui/icons.js';

const PLACES = [
  ['Control Center', 'Hold it open → Add a Control → Shortcuts.'],
  ['Lock Screen', 'Customise → swap a bottom button → Shortcut.'],
  ['Action Button', 'Settings → Action Button → Shortcut.'],
  ['Back Tap', 'Settings → Accessibility → Touch → Back Tap.'],
  ['Siri', 'Say “Check Voice”.'],
];

function fact(name, title, text) {
  return h('div', { class: 'copy span-4' }, h('div', { style: 'width:100%' }, art(name)), h('h3', {}, title), h('p', {}, text));
}

export function createAboutView() {
  const appUrl = `${location.origin}${import.meta.env.BASE_URL}`;
  const autoUrl = `${appUrl}?listen=1`;
  const qr = h('canvas', { class: 'qr' });
  QRCode.toCanvas(qr, config.shortcutUrl || appUrl, { width: 208, margin: 2, color: { dark: '#2f3e46', light: '#fefae0' } }).catch(() => {});

  const el = h('section', { class: 'view about' },
    section(false, h('div', { class: 'grid' },
      h('div', { class: 'copy span-12' }, h('div', { class: 'eyebrow' }, 'About'), h('h1', {}, 'A second ear, in your pocket')),
      fact('private', 'Stays with you', 'Sound never leaves your phone. Only results are saved.'),
      fact('hint', 'A hint, not proof', 'It can be wrong. Recordings often come out “Uncertain”.'),
      fact('phone', 'Keep it close', 'Safari → Share → Add to Home Screen. Keeps your history, too.'))),
    section(true, h('div', { class: 'grid' },
      h('div', { class: 'copy span-5' },
        h('div', { class: 'eyebrow' }, 'Shortcut'),
        h('h2', {}, 'One tap to listen'),
        h('p', {}, config.shortcutUrl ? 'Get the shortcut, then put it where you like.' : 'In Shortcuts, add “Open URLs”, paste this link and name it “Check Voice”.'),
        h('div', { class: 'row' }, config.shortcutUrl ? button('Get the shortcut', { variant: 'primary', href: config.shortcutUrl }) : copyButton('Copy link', autoUrl, 'primary')),
        qr,
        h('span', { class: 'eyebrow' }, config.shortcutUrl ? 'Scan for the shortcut' : 'Scan to open the app')),
      h('div', { class: 'span-7' }, ...PLACES.map(([title, text]) => h('details', {}, h('summary', {}, title), h('p', {}, text))),
        h('details', {}, h('summary', {}, 'Microphone asks every time?'), h('p', {}, 'Settings → Apps → Safari → Microphone → Allow.'))))));

  return { el };
}
