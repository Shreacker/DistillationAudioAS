// ###
import { DurableObject } from 'cloudflare:workers';

const IDLE_MS = 10 * 60 * 1000;
const RELAYED = new Set(['offer', 'answer', 'candidate', 'bye']);
const MAX_MESSAGE = 64 * 1024;

export class Room extends DurableObject {
  roleOf(ws) {
    return this.ctx.getTags(ws)[0];
  }

  others(ws) {
    return this.ctx.getWebSockets().filter((s) => s !== ws);
  }

  async touch() {
    await this.ctx.storage.setAlarm(Date.now() + IDLE_MS);
  }

  async fetch(request) {
    if (request.headers.get('Upgrade') !== 'websocket') return new Response('Expected WebSocket', { status: 426 });
    const sockets = this.ctx.getWebSockets();
    const [client, server] = Object.values(new WebSocketPair());
    if (sockets.length >= 2) {
      server.accept();
      server.send(JSON.stringify({ type: 'full' }));
      server.close(4001, 'Room full');
      return new Response(null, { status: 101, webSocket: client });
    }
    const role = sockets.some((s) => this.roleOf(s) === 'host') ? 'guest' : 'host';
    this.ctx.acceptWebSocket(server, [role]);
    server.send(JSON.stringify({ type: 'joined', role, peers: sockets.length + 1 }));
    for (const s of sockets) s.send(JSON.stringify({ type: 'peer-joined' }));
    await this.touch();
    return new Response(null, { status: 101, webSocket: client });
  }

  async webSocketMessage(ws, message) {
    if (typeof message !== 'string' || message.length > MAX_MESSAGE) return;
    let data;
    try {
      data = JSON.parse(message);
    } catch {
      return;
    }
    if (!data || !RELAYED.has(data.type)) return;
    for (const s of this.others(ws)) s.send(message);
    await this.touch();
  }

  async leave(ws, code, reason) {
    for (const s of this.others(ws)) {
      try {
        s.send(JSON.stringify({ type: 'peer-left' }));
      } catch {}
    }
    try {
      ws.close(code, reason);
    } catch {}
  }

  async webSocketClose(ws, code, reason) {
    await this.leave(ws, code === 1005 ? 1000 : code, reason);
  }

  async webSocketError(ws) {
    await this.leave(ws, 1011, 'error');
  }

  async alarm() {
    for (const s of this.ctx.getWebSockets()) {
      try {
        s.close(1000, 'Idle');
      } catch {}
    }
    await this.ctx.storage.deleteAll();
  }
}
