// ###
import { Room } from './room.js';

export { Room };

const ALPHABET = 'abcdefghjkmnpqrstuvwxyz23456789';
const ROOM_ID = /^[a-z2-9]{8}$/;
const FALLBACK_ICE = [{ urls: 'stun:stun.cloudflare.com:3478' }];

function allowedOrigin(env, origin) {
  const list = (env.ALLOWED_ORIGINS || '*').split(',').map((s) => s.trim()).filter(Boolean);
  if (list.includes('*')) return '*';
  return origin && list.includes(origin) ? origin : null;
}

function corsHeaders(env, request) {
  const allow = allowedOrigin(env, request.headers.get('Origin'));
  return allow
    ? {
        'Access-Control-Allow-Origin': allow,
        'Access-Control-Allow-Methods': 'GET, POST, OPTIONS',
        'Access-Control-Allow-Headers': 'Content-Type',
        'Access-Control-Max-Age': '86400',
        Vary: 'Origin',
      }
    : { Vary: 'Origin' };
}

function json(body, status, headers) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json', 'Cache-Control': 'no-store', ...headers },
  });
}

function newRoomId() {
  const bytes = crypto.getRandomValues(new Uint8Array(8));
  return Array.from(bytes, (b) => ALPHABET[b % ALPHABET.length]).join('');
}

async function iceServers(env) {
  if (!env.TURN_KEY_ID || !env.TURN_KEY_API_TOKEN) return FALLBACK_ICE;
  const res = await fetch(`https://rtc.live.cloudflare.com/v1/turn/keys/${env.TURN_KEY_ID}/credentials/generate-ice-servers`, {
    method: 'POST',
    headers: { Authorization: `Bearer ${env.TURN_KEY_API_TOKEN}`, 'Content-Type': 'application/json' },
    body: JSON.stringify({ ttl: 3600 }),
  });
  if (!res.ok) return FALLBACK_ICE;
  const data = await res.json();
  const list = Array.isArray(data.iceServers) ? data.iceServers : [data.iceServers];
  return list
    .filter(Boolean)
    .map((s) => ({ ...s, urls: (Array.isArray(s.urls) ? s.urls : [s.urls]).filter((u) => !/:53(\?|$)/.test(u)) }))
    .filter((s) => s.urls.length);
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    const cors = corsHeaders(env, request);
    if (request.method === 'OPTIONS') return new Response(null, { status: 204, headers: cors });

    if (url.pathname === '/room' && request.method === 'POST') {
      if (!cors['Access-Control-Allow-Origin']) return json({ error: 'Origin not allowed' }, 403, cors);
      return json({ room: newRoomId() }, 200, cors);
    }

    if (url.pathname === '/turn' && request.method === 'GET') {
      if (!cors['Access-Control-Allow-Origin']) return json({ error: 'Origin not allowed' }, 403, cors);
      return json({ iceServers: await iceServers(env) }, 200, cors);
    }

    const m = url.pathname.match(/^\/ws\/([^/]+)$/);
    if (m) {
      if (!ROOM_ID.test(m[1])) return json({ error: 'Invalid room' }, 400, cors);
      if (request.headers.get('Upgrade') !== 'websocket') return json({ error: 'Expected WebSocket' }, 426, cors);
      if (!allowedOrigin(env, request.headers.get('Origin'))) return json({ error: 'Origin not allowed' }, 403, cors);
      const stub = env.ROOMS.get(env.ROOMS.idFromName(m[1]));
      return stub.fetch(request);
    }

    if (url.pathname === '/') return json({ ok: true, service: 'aas-demo-signaling' }, 200, cors);
    return json({ error: 'Not found' }, 404, cors);
  },
};
