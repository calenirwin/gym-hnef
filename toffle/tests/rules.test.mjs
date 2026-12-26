import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {start,position,replay,play,legal,targets,moves,enclosed,fort} from '../public/rules.mjs';
import {choose} from '../public/opponent.mjs';
function arrange(a,d,k,turn='A'){
  const b=Array(121).fill('.');
  for(const i of a)b[i]='A';
  for(const i of d)b[i]='D';
  b[k]='K';return position(b,turn);
}
test('opening and movement',()=>{
  const s=start();assert.equal(moves(s).length,116);
  assert.throws(()=>play(s,3,0));
  assert.throws(()=>play(s,3,4));
  assert.throws(()=>play(s,3,15));
  assert.throws(()=>play(s,38,37));
  const t=arrange([56],[],59);
  assert.equal(targets(t.board,56).includes(60),false);
  const thru=arrange([56],[],72);
  assert.equal(legal(thru,56,60),false);assert.equal(legal(thru,56,61),true);
});
test('hostile squares, armed king and simultaneous capture',()=>{
  assert.deepEqual(play(arrange([13],[1],60),13,2).last.captures,[1]);
  assert.deepEqual(play(arrange([59],[69],78,'D'),69,58).last.captures,[59]);
  assert.deepEqual(play(arrange([59],[47],60,'D'),47,58).last.captures,[59]);
  assert.deepEqual(play(arrange([36,56,80,63],[47,57,69],75),63,58).last.captures.sort(),[47,57,69]);
});
test('strong king at throne, beside throne, at edge and escaping',()=>{
  const s=arrange([49,59,61,72],[],60);
  assert.equal(play(s,72,71).reason,'king_captured');
  assert.equal(play(arrange([48,58,71],[],59),71,70).winner,'A');
  assert.equal(play(arrange([4,6,17],[],5),17,16).board[5],'K');
  assert.equal(play(arrange([31],[],5,'D'),5,0).reason,'king_escaped');
});
test('shield wall requires a flanking move and spares the king',()=>{
  const s=arrange([1,13,14,15],[2,3],60);
  assert.deepEqual(play(s,15,4).last.captures,[3,2]);
  assert.deepEqual(play(arrange([1,4,13,25],[2,3],60),25,14).last.captures,[]);
  assert.deepEqual(play(arrange([1,13,14,15],[2],3),15,4).last.captures,[2]);
});
test('enclosure requires all guards to be isolated',()=>{
  const a=[38,48,50,58,62,70,72,82];
  assert.ok(enclosed(arrange(a,[49],60).board));
  assert.ok(!enclosed(arrange(a,[49,8],60).board));
});
test('both published forts and broken walls',()=>{
  const fixtures=JSON.parse(readFileSync(new URL('../../tests/fixtures/exit-forts.json',import.meta.url)));
  for(const f of fixtures) {
    const b=[...f.board.join('')];b[5]='A';
    assert.ok(fort(b));b[b.indexOf('D')]='.';assert.ok(!fort(b));
  }
});
test('the third occurrence loses for the defenders',()=>{
  let s=arrange([3],[89],60);
  for(let i=0;i<2;i++) for(const m of [[3,4],[89,90],[4,3],[90,89]])s=play(s,...m);
  assert.equal(s.reason,'defender_repetition');assert.equal(s.winner,'A');
});
test('bot makes immediate winning moves on both sides',()=>{
  for(const level of ['easy','normal','hard']){
    const attack=arrange([49,59,61,72],[],60);
    const rescue=arrange([31],[],5,'D');
    for(const s of [attack,rescue])assert.equal(play(s,...choose(s,level)).winner,s.turn);
  }
});
test('seeded self-play runs to a legal finish and replays',()=>{
  let seed=7351;
  const rng=()=>((seed=seed*48271%2147483647)/2147483647);
  let s=start();const log=[];
  for(let i=0;i<160&&!s.winner;i++){
    const action=choose(s,s.turn==='D'?'normal':'easy',rng,10000);
    log.push(action);s=play(s,...action);
  }
  assert.ok(s.winner);
  assert.deepEqual(replay(log).at(-1),s);assert.equal(moves(s).length,0);
});
