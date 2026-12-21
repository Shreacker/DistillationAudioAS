// ###
import { Capture, openMic, stopStream } from '../audio/source.js';
import { decodeFile } from '../audio/file.js';
import { AnalysisSession } from '../analysis/session.js';
import { classify, finalVerdict, LABELS, listenStop, rolling } from '../analysis/verdict.js';
import { inference } from '../infer/client.js';
import { settings } from '../settings.js';
import { addHistory } from '../storage/db.js';
import { button, choice, createHero, createStage, h, legend, modal, section, tile, verdictText } from '../ui/dom.js';
import { debugInfo } from '../debug.js';

export function createListenView() {
  const stage = createStage();
  const hero = createHero(stage);
  const fileInput = h('input', { type: 'file', accept: 'audio/*,.m4a,.mp3,.wav,.flac,.ogg', hidden: true });
  const el = h('section', { class: 'view listen' },
    section(false, hero.el, fileInput),
    section(true, h('div', { class: 'grid tiles' },
      tile('#call', 'call', 'On a call', 'Check who you talk to'),
      tile('#history', 'history', 'Looking back', 'See past checks'))));

  let state = 'idle';
  let cap = null;
  let stream = null;
  let session = null;
  let timer = null;
  let override = null;

  function idleActions(label) {
    return [
      button(label, { variant: 'primary', icon: 'listen', onclick: () => start(true, null) }),
      button('Open a file', { icon: 'file', onclick: () => fileInput.click() }),
    ];
  }

  function setState(next, label = 'Listen') {
    state = next;
    el.dataset.state = next;
    if (next === 'idle') hero.actions(...idleActions(label));
    else if (next === 'listening') hero.actions(button('Stop', { variant: 'primary', icon: 'stop', onclick: () => finish('manual') }));
    else hero.actions(button('One moment', { variant: 'primary', disabled: true }));
  }

  function home() {
    stage.idle();
    hero.eyebrow('Ready');
    hero.say('Is this voice real?', 'Hold your phone near the voice.');
    hero.extra();
    setState('idle');
  }

  function opts() {
    const s = settings();
    return { mode: s.listenMode, fixedSec: s.fixedSec, minSec: s.minSec, maxSec: s.maxSec, agree: 3, margin: s.confidence - 0.5, ...override };
  }

  async function teardown() {
    clearInterval(timer);
    timer = null;
    stopStream(stream);
    stream = null;
    if (cap) await cap.close();
    cap = null;
  }

  async function finish(reason) {
    if (state !== 'listening') return;
    setState('finishing');
    await teardown();
    const windows = await session.finish({ tail: reason !== 'agreement' });
    const o = opts();
    const v = finalVerdict(windows, { margin: o.margin, last: o.mode === 'early' && reason !== 'manual' ? o.agree : 0 });
    await showResult(v, windows, { mode: 'listen', reason });
    override = null;
  }

  async function showResult(v, windows, entry) {
    const sum = session.summary();
    stage.result(windows);
    hero.eyebrow(entry.fileName || 'Result');
    hero.say(...verdictText(v.decision));
    hero.extra(legend(windows));
    setState('idle', 'Listen again');
    try {
      await addHistory({ ...entry, decision: v.decision, overall: v.p, ...sum });
    } catch {}
  }

  async function checkFile(file, source) {
    if (state !== 'idle') return;
    setState('starting');
    stage.loading();
    hero.extra();
    hero.eyebrow(file.name);
    hero.say('Reading');
    try {
      const { samples, truncated } = await decodeFile(file);
      await inference.ready;
      let failure = null;
      session = new AnalysisSession({
        inference,
        source,
        onError: (err) => {
          failure = err;
        },
      });
      hero.say('Checking', truncated ? 'Using the first 60 seconds.' : '');
      session.feed(samples);
      await session.pending;
      const windows = await session.finish();
      if (failure) throw failure;
      await showResult(finalVerdict(windows, { margin: opts().margin, minWindows: 1 }), windows, { mode: 'file', fileName: file.name });
    } catch (err) {
      await fail('Can’t read this file', err && err.name === 'EncodingError' ? 'Try M4A, MP3 or WAV.' : err.message || String(err));
    }
  }

  function askSource(file) {
    modal('Where is it from?', null, (close) => [
      choice('listen', 'A recording', 'Voice memo, call, or video sound', () => {
        close();
        checkFile(file, 'mic');
      }),
      choice('digital', 'Straight from a computer', 'Never passed through a microphone', () => {
        close();
        checkFile(file, 'clean');
      }),
    ]);
  }

  async function fail(title, message) {
    await teardown();
    stage.idle();
    hero.eyebrow('Try again');
    hero.say(title, message);
    hero.extra();
    setState('idle');
  }

  async function start(fromGesture, once) {
    if (state !== 'idle') return;
    if (once !== undefined) override = once;
    setState('starting');
    stage.loading();
    hero.extra();
    hero.eyebrow('Listen');
    hero.say('Getting ready', 'Allow the microphone if asked.');
    const s = settings();
    cap = Capture.create({ browserResample: s.browserResample });
    try {
      stream = await openMic(true);
    } catch (err) {
      return err && err.name === 'NotAllowedError'
        ? fail('Microphone is off', 'Turn it on in Settings → Apps → Safari → Microphone.')
        : fail('No microphone', err.message || String(err));
    }
    if (!(await cap.ensureRunning(fromGesture ? 2000 : 800))) {
      const once = override;
      await teardown();
      home();
      modal('Ready when you are', null, (close) => [
        button('Tap to listen', {
          variant: 'primary',
          icon: 'listen',
          onclick: () => {
            close();
            start(true, once);
          },
        }),
      ]);
      return;
    }
    try {
      await inference.ready;
    } catch (err) {
      return fail('The model didn’t load', err.message);
    }
    const o = opts();
    session = new AnalysisSession({
      inference,
      onLevel: (p) => state === 'listening' && stage.level(p),
      onError: (err) => hero.say('Something went wrong', err.message),
      onWindow: (w, windows) => {
        debugInfo({ lastWindowMs: Math.round(w.ms), lastScore: w.score });
        if (state !== 'listening') return;
        const p = rolling(windows);
        hero.say('Listening', p === null ? 'Waiting for a voice.' : `${LABELS[classify(p, o.margin)]} so far`);
        if (listenStop(windows, session.seconds, o).reason === 'agreement') finish('agreement');
      },
    });
    debugInfo({ captureRate: cap.sampleRate });
    await cap.attach(stream, (x, raw) => {
      if (state !== 'listening') return;
      session.feed(x, raw);
      const r = listenStop(session.windows, session.seconds, o);
      if (r.done && r.reason !== 'agreement') finish(r.reason);
    });
    stage.live();
    hero.say('Listening', 'Keep the voice close.');
    setState('listening');
    const clock = h('span', { class: 'mono' });
    hero.extra(clock);
    const limit = o.mode === 'fixed' ? o.fixedSec : o.maxSec;
    const tick = () => {
      clock.textContent = `${session.seconds.toFixed(1)} / ${limit} s`;
    };
    tick();
    timer = setInterval(tick, 100);
  }

  fileInput.addEventListener('change', () => {
    const file = fileInput.files[0];
    fileInput.value = '';
    if (file && state === 'idle') askSource(file);
  });

  home();
  return { el, start };
}
