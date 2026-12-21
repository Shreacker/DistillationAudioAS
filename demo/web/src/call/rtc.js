// ###
import { fetchIceServers, Signaling } from './signaling.js';

export class CallSession {
  constructor({ signalUrl, room, localStream, onRemoteStream, onState }) {
    this.signalUrl = signalUrl;
    this.room = room;
    this.localStream = localStream;
    this.onRemoteStream = onRemoteStream;
    this.onState = onState;
    this.pc = null;
    this.sig = null;
    this.role = null;
    this.pendingCandidates = [];
    this.ended = false;
    this.remoteStream = null;
  }

  state(s, detail) {
    if (!this.ended || s === 'ended') this.onState(s, detail);
  }

  async start() {
    const iceServers = await fetchIceServers(this.signalUrl);
    this.pc = new RTCPeerConnection({ iceServers });
    for (const track of this.localStream.getTracks()) this.pc.addTrack(track, this.localStream);
    this.pc.onicecandidate = (e) => {
      if (e.candidate) this.sig.send({ type: 'candidate', candidate: e.candidate.toJSON() });
    };
    this.pc.ontrack = (e) => {
      const stream = e.streams[0] || new MediaStream([e.track]);
      if (this.remoteStream === stream) return;
      this.remoteStream = stream;
      this.onRemoteStream(stream);
    };
    this.pc.onconnectionstatechange = () => {
      const s = this.pc.connectionState;
      if (s === 'connected') this.state('connected');
      else if (s === 'failed') this.end('Connection failed');
      else if (s === 'disconnected') this.state('reconnecting');
    };

    this.sig = new Signaling(this.signalUrl, this.room)
      .on('joined', (m) => {
        this.role = m.role;
        this.state('waiting', m);
        if (m.role === 'host' && m.peers >= 2) this.makeOffer();
      })
      .on('peer-joined', () => {
        this.state('connecting');
        if (this.role === 'host') this.makeOffer();
      })
      .on('offer', async (m) => {
        this.state('connecting');
        await this.pc.setRemoteDescription(m.sdp);
        await this.flushCandidates();
        const answer = await this.pc.createAnswer();
        await this.pc.setLocalDescription(answer);
        this.sig.send({ type: 'answer', sdp: this.pc.localDescription.toJSON() });
      })
      .on('answer', async (m) => {
        await this.pc.setRemoteDescription(m.sdp);
        await this.flushCandidates();
      })
      .on('candidate', async (m) => {
        if (!this.pc.remoteDescription) this.pendingCandidates.push(m.candidate);
        else await this.pc.addIceCandidate(m.candidate).catch(() => {});
      })
      .on('bye', () => this.end('The other person hung up'))
      .on('peer-left', () => this.end('The other person left'))
      .on('full', () => this.end('This call already has two people'))
      .on('close', () => {
        if (!this.ended && this.pc.connectionState !== 'connected') this.end('Call server disconnected');
      });
    await this.sig.connect();
  }

  async makeOffer() {
    const offer = await this.pc.createOffer();
    await this.pc.setLocalDescription(offer);
    this.sig.send({ type: 'offer', sdp: this.pc.localDescription.toJSON() });
  }

  async flushCandidates() {
    const list = this.pendingCandidates;
    this.pendingCandidates = [];
    for (const c of list) await this.pc.addIceCandidate(c).catch(() => {});
  }

  end(reason = 'Call ended', notify = false) {
    if (this.ended) return;
    if (notify && this.sig) this.sig.send({ type: 'bye' });
    this.ended = true;
    if (this.sig) this.sig.close();
    if (this.pc) this.pc.close();
    this.onState('ended', { reason });
  }
}
