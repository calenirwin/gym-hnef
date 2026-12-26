// A separate Worker for invite games. Solo and local games never contact it.
import {start, legal, play, other} from './public/rules.mjs';

const origins=new Set(['https://calenirwin.com','https://www.calenirwin.com','https://calenirwin.github.io']);
const token=s=>typeof s==='string' && /^[0-9a-f]{32}$/.test(s);
const day=86400000;
const reject=(status=403)=>new Response('Unavailable',{status});
export default {
  async fetch(req,env){
    const url=new URL(req.url);
    if(req.method==='GET' && url.pathname==='/health')return new Response('Toffle rooms v1');
    if(!origins.has(req.headers.get('Origin')) || req.method!=='GET')return reject();
    const id=url.pathname.slice(1);
    if(!token(id)||req.headers.get('Upgrade')?.toLowerCase()!=='websocket')return reject(400);
    if(env.LIMIT && !(await env.LIMIT.limit({key:req.headers.get('CF-Connecting-IP')||''})).success)return reject(429);
    return env.TABLE.getByName(id).fetch(req);
  }
};

export class Table {
  constructor(ctx) {
    this.ctx=ctx;
    this.storage=ctx.storage;
    ctx.blockConcurrencyWhile(async()=>{
      this.room=await this.storage.get('game')||null;
    });
  }
  async fetch(){
    if(this.ctx.getWebSockets().length>=6)return reject(429);
    const [client,server]=Object.values(new WebSocketPair());
    this.ctx.acceptWebSocket(server);
    if(!this.room)await this.storage.setAlarm(Date.now()+90000);
    return new Response(null,{status:101,webSocket:client});
  }
  async save(){
    const r=this.room;
    r.until=Date.now()+day;
    await Promise.all([this.storage.put('game',r),this.storage.setAlarm(r.until)]);
  }
  broadcast(except){
    if(!this.room)return;
    const peers=this.ctx.getWebSockets().filter(s=>s!==except && s.readyState===1 && s.deserializeAttachment());
    for(const s of peers) {
      const you=s.deserializeAttachment();
      const online=peers.some(p=>p.deserializeAttachment()!==you);
      try {
        s.send(JSON.stringify({type:'sync',you,online,paired:!!this.room.guest,log:this.room.log}));
      }catch{}
    }
  }
  async webSocketMessage(ws,raw){
    if(typeof raw!=='string'||raw.length>380)return ws.close(4003,'Invalid input');
    let m;
    try{m=JSON.parse(raw)}catch{return ws.close(4003,'Invalid input')}
    if(!m || typeof m!=='object')return ws.close(4003,'Invalid input');
    const seat=ws.deserializeAttachment();
    if(!seat) {
      if(m.type!=='hello'||!token(m.key))return ws.close(4003,'Invite required');
      if(!this.room && m.host && token(m.invite) && ['A','D'].includes(m.side)){
        this.room={host:m.key,side:m.side,invite:m.invite,log:[],state:start()};
        await this.save();
      }
      const r=this.room;
      if(!r || r.until<Date.now())return ws.close(4004,'Expired');
      if(m.key===r.host) ws.serializeAttachment(r.side);
      else if(m.key===r.guest) ws.serializeAttachment(other(r.side));
      else if(!r.guest && token(m.invite) && r.invite===m.invite){
        r.guest=m.key;r.invite=null;
        ws.serializeAttachment(other(r.side));await this.save();
      }else return ws.close(4003,'Seat taken');
      this.broadcast();return;
    }
    const r=this.room;
    if(!r||r.until<Date.now())return ws.close(4004,'Expired');
    if(m.type!=='move'||!r.guest||r.state.turn!==seat||m.ply!==r.log.length||!legal(r.state,m.from,m.to))
      return ws.close(4009,'Refresh position');
    r.state=play(r.state,m.from,m.to);
    r.log.push([m.from,m.to]);
    // Captures make earlier positions unreachable. Keep the full replay log.
    if(r.state.last.captures.length)r.state.history=r.state.history.slice(-1);
    await this.save();
    this.broadcast();
  }
  webSocketClose(ws){this.broadcast(ws)}
  webSocketError(ws){this.broadcast(ws)}
  async alarm(){
    if(this.room && this.room.until>Date.now()){
      await this.storage.setAlarm(this.room.until);return;
    }
    for(const ws of this.ctx.getWebSockets())ws.close(4004,'Expired');
    this.room=null;
    await this.storage.deleteAll();
  }
}
