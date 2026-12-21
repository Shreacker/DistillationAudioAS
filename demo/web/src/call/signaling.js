// ###
const FALLBACK_ICE = [{ urls: 'stun:stun.cloudflare.com:3478' }];

export async function createRoom(baseUrl) {
  const res = await fetch(`${baseUrl}/room`, { method: 'POST' });
  if (!res.ok) throw new Error(`Could not create a room (HTTP ${res.status})`);
  return (await res.json()).room;
}

export async function fetchIceServers(baseUrl) {
  try {
    const res = await fetch(`${baseUrl}/turn`);
    if (!res.ok) return FALLBACK_ICE;
    const j = await res.json();
    return Array.isArray(j.iceServers) && j.iceServers.length ? j.iceServers : FALLBACK_ICE;
  } catch {
    return FALLBACK_ICE;
  }
}

export class Signaling {
  constructor(baseUrl, room) {
    this.url = `${baseUrl.replace(/^http/, 'ws')}/ws/${encodeURIComponent(room)}`;
    this.ws = null;
    this.handlers = new Map();
  }

  on(type, fn) {
    this.handlers.set(type, fn);
    return this;
  }

  connect() {
    return new Promise((resolve, reject) => {
      const ws = new WebSocket(this.url);
      this.ws = ws;
      let opened = false;
      ws.onopen = () => {
        opened = true;
        resolve();
      };
      ws.onerror = () => {
        if (!opened) reject(new Error('Could not reach the call server'));
      };
      ws.onclose = (e) => {
        const fn = this.handlers.get('close');
        if (fn) fn(e);
      };
      ws.onmessage = (e) => {
        let msg;
        try {
          msg = JSON.parse(e.data);
        } catch {
          return;
        }
        const fn = this.handlers.get(msg.type);
        if (fn) fn(msg);
      };
    });
  }

  send(msg) {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) this.ws.send(JSON.stringify(msg));
  }

  close() {
    if (this.ws) {
      this.ws.onclose = null;
      this.ws.close();
    }
  }
}
