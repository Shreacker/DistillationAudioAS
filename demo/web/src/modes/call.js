// ###
import QRCode from 'qrcode';
import { Capture, micConstraints, stopStream } from '../audio/source.js';
import { AnalysisSession } from '../analysis/session.js';
import { classify, finalVerdict, LABELS, rolling } from '../analysis/verdict.js';
import { CallSession } from '../call/rtc.js';
import { createRoom } from '../call/signaling.js';
import { inference } from '../infer/client.js';
import { config, settings } from '../settings.js';
import { addHistory } from '../storage/db.js';
import { button, copyButton, createHero, createStage, emptyState, h, legend, section, verdictText } from '../ui/dom.js';
import { debugInfo } from '../debug.js';

function fmt(sec) {
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  return `${m}:${String(s).padStart(2, '0')}`;
}

export function createCallView({ room: invitedRoom }) {
  const audioEl = h('audio', { autoplay: true });
  audioEl.setAttribute('playsinline', '');

  if (!config.signalUrl) {
    const el = h('section', { class: 'view call' },
      section(false, h('h1', { class: 'grid' }, 'Calls')),
      section(true, emptyState('call', 'Calls aren’t set up on this site yet.', 'Listen instead', { href: '#listen', icon: 'listen' })));
    return { el };
  }

  const stage = createStage();
  const hero = createHero(stage);
  const el = h('section', { class: 'view call' }, section(false, hero.el, audioEl));

  let call = null;
  let cap = null;
  let localStream = null;
  let session = null;
  let timer = null;
  let connectedAt = 0;
  let busy = false;

  function home() {
    stage.idle();
    hero.extra();
    hero.eyebrow(invitedRoom ? 'Invitation' : 'Call');
    if (invitedRoom) hero.say('Someone is waiting', 'You’ll both see a live voice check.');
    else hero.say('Call with a second ear', 'Share a link. Their voice is checked as you talk.');
    hero.actions(button(invitedRoom ? 'Join call' : 'Start call', { variant: 'primary', icon: 'call', onclick: () => begin(invitedRoom ? 'guest' : 'host') }));
  }

  function waiting(room) {
    const link = `${location.origin}${import.meta.env.BASE_URL}?room=${room}#call`;
    const canvas = h('canvas', { class: 'qr' });
    QRCode.toCanvas(canvas, link, { width: 208, margin: 2, color: { dark: '#2f3e46', light: '#fefae0' } }).catch(() => {});
    stage.cover(canvas, 'QR code for the call link');
    hero.eyebrow('Waiting');
    hero.say('Invite someone', 'Scan the code, or send the link.');
    hero.extra(h('span', { class: 'mono' }, room));
    hero.actions(
      navigator.share && button('Share', { variant: 'primary', icon: 'share', onclick: () => navigator.share({ title: 'Voice call', text: 'Join my voice call', url: link }).catch(() => {}) }),
      copyButton('Copy link', link, navigator.share ? 'secondary' : 'primary'),
      button('Cancel', { variant: 'ghost', onclick: () => call && call.end('Call cancelled', true) }));
  }

  function connecting(title) {
    stage.loading();
    hero.eyebrow('Call');
    hero.say(title);
    hero.extra();
    hero.actions(button('Cancel', { variant: 'ghost', onclick: () => call && call.end('Call cancelled', true) }));
  }

  function inCall() {
    const clock = h('span', { class: 'mono' }, '0:00');
    stage.live();
    hero.eyebrow('Their voice');
    hero.say('Listening', 'Talk as usual.');
    hero.extra(clock);
    hero.actions(button('End call', { variant: 'primary', icon: 'stop', onclick: () => call && call.end('You ended the call', true) }));
    timer = setInterval(() => {
      clock.textContent = fmt((performance.now() - connectedAt) / 1000);
    }, 500);
  }

  async function teardown() {
    clearInterval(timer);
    timer = null;
    stopStream(localStream);
    localStream = null;
    audioEl.srcObject = null;
    if (cap) await cap.close();
    cap = null;
  }

  async function ended(reason) {
    await teardown();
    let windows = [];
    if (session) {
      windows = await session.finish({ tail: false });
      const v = finalVerdict(windows, { margin: settings().confidence - 0.5 });
      const sum = session.summary();
      sum.durationSec = connectedAt ? Math.round((performance.now() - connectedAt) / 100) / 10 : sum.durationSec;
      if (windows.length) {
        hero.say(...verdictText(v.decision));
        try {
          await addHistory({ mode: 'call', reason, decision: v.decision, overall: v.p, ...sum });
        } catch {}
      }
    }
    if (windows.length) {
      stage.result(windows);
      hero.eyebrow(reason);
      hero.extra(legend(windows));
    } else {
      stage.idle();
      hero.eyebrow('Call');
      hero.say(reason);
      hero.extra();
    }
    session = null;
    call = null;
    connectedAt = 0;
    busy = false;
    invitedRoom = null;
    if (location.search) history.replaceState(null, '', `${location.pathname}${location.hash}`);
    hero.actions(button('New call', { variant: 'primary', icon: 'call', onclick: () => begin('host') }));
  }

  async function onRemoteStream(stream) {
    audioEl.srcObject = stream;
    audioEl.play().catch(() => {});
    await inference.ready;
    const margin = settings().confidence - 0.5;
    session = new AnalysisSession({
      inference,
      onLevel: (p) => connectedAt && stage.level(p),
      onWindow: (w, windows) => {
        debugInfo({ lastWindowMs: Math.round(w.ms), lastScore: w.score });
        if (!connectedAt) return;
        const p = rolling(windows);
        if (p === null) hero.say('Listening', 'Waiting for a voice.');
        else hero.say(LABELS[classify(p, margin)], 'So far');
      },
      onError: (err) => hero.say('Something went wrong', err.message),
    });
    await cap.attach(stream, (x, raw) => session && session.feed(x, raw));
    debugInfo({ captureRate: cap.sampleRate });
  }

  function onState(s, detail) {
    if (s === 'waiting' && detail.role === 'host' && detail.peers < 2) waiting(call.room);
    else if (s === 'connecting') connecting('Connecting');
    else if (s === 'connected') {
      if (!connectedAt) {
        connectedAt = performance.now();
        inCall();
      }
      hero.eyebrow('Their voice');
    } else if (s === 'reconnecting') hero.eyebrow('Reconnecting');
    else if (s === 'ended') ended(detail.reason);
  }

  async function begin(role) {
    if (busy) return;
    busy = true;
    const s = settings();
    cap = Capture.create({ browserResample: s.browserResample });
    audioEl.play().catch(() => {});
    connecting('Getting ready');
    try {
      localStream = await navigator.mediaDevices.getUserMedia(micConstraints(s.analysisQuality));
      await cap.ensureRunning(2000);
      const room = role === 'host' ? await createRoom(config.signalUrl) : invitedRoom;
      call = new CallSession({ signalUrl: config.signalUrl, room, localStream, onRemoteStream, onState });
      await call.start();
    } catch (err) {
      if (call) call.end(err.message || String(err));
      else ended(err && err.name === 'NotAllowedError'
        ? 'Microphone is off'
        : err.message || String(err));
    }
  }

  home();
  return { el };
}
