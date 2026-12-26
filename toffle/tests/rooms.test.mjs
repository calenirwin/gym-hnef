import test from 'node:test';
import assert from 'node:assert/strict';
import api,{Table} from '../rooms.mjs';
function socket(){
  return {readyState:1,send(s){this.data=JSON.parse(s)},close(n){this.closed=n;this.readyState=3},
    serializeAttachment(data){this.tag=data},deserializeAttachment(){return this.tag}};
}
test('private seats, legality, room recovery and expiry',async()=>{
  let db,initial;
  const host=socket(),guest=socket(),intruder=socket(),again=socket();
  const ctx={storage:{get:()=>db,put:(_,v)=>db=structuredClone(v),setAlarm:()=>{},deleteAll:()=>db=null},
    blockConcurrencyWhile:cb=>initial=cb(),getWebSockets:()=>[host,guest,intruder,again]};
  let table=new Table(ctx);await initial;
  const message=(ws,obj)=>table.webSocketMessage(ws,JSON.stringify(obj));
  const invite='e'.repeat(32);
  const hello={type:'hello',host:true,key:'a'.repeat(32),invite,side:'D'};
  await message(host,hello);
  assert.equal(host.data.paired,false);
  await message(guest,{type:'hello',key:'b'.repeat(32),invite});
  assert.equal(host.data.online,true);assert.equal(guest.data.you,'A');
  await message(intruder,{type:'hello',key:'c'.repeat(32),invite});
  assert.equal(intruder.closed,4003);
  await message(guest,{type:'move',from:3,to:2,ply:0});
  assert.deepEqual(host.data.log,[[3,2]]);
  await message(guest,{type:'move',from:38,to:37,ply:1});
  assert.equal(guest.closed,4009);
  table=new Table(ctx);await initial;
  await message(again,{type:'hello',key:'b'.repeat(32)});
  assert.equal(again.data.you,'A');
  assert.deepEqual(again.data.log,[[3,2]]);
  await message(host,{type:'move',from:38,to:37,ply:1});
  assert.equal(again.data.log.length,2);
  table.room.until=0;
  await table.alarm();assert.equal(db,null);assert.equal(host.closed,4004);
});
test('health and origin filter',async()=>{
  assert.equal((await api.fetch(new Request('https://example.org/no'))).status,403);
  assert.equal((await api.fetch(new Request('https://example.org/health'))).status,200);
});
