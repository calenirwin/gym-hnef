// Everyone, including a future trained policy, plays through the same transitions.
import {near, rays, corners, moves, advance, targets, isEdge} from './rules.mjs';

const dirsToCorner = Array.from({length:121},(_,i)=>
  Math.min(i%11,10-i%11)+Math.min(Math.floor(i/11),10-Math.floor(i/11)));
export function situation(b) {
  let attackers=0,defenders=0;
  for(const p of b) { if(p==='A') attackers++; if(p==='D') defenders++; }
  const k=b.indexOf('K');
  const pressure=k<0?4:near[k].filter(q=>b[q]==='A').length;
  const distance=k<0?10:dirsToCorner[k];
  const lanes=k<0?0:targets(b,k).filter(q=>corners.includes(q)).length;
  return {k,attackers,defenders,pressure,distance,lanes};
}
// Exact defender-facing port of src/hnef/policies.py evaluate, heuristic-v1.
export function baseline(s) {
  if(s.winner) return s.winner==='D'?1:-1;
  const {attackers,defenders,pressure,distance,lanes}=situation(s.board);
  const value=.35*(defenders/12-attackers/24)+.25*(1-distance/10)+.3*lanes/4-.1*pressure/4;
  return Math.min(.9,Math.max(-.9,value));
}
export function evaluate(s) {
  if(s.winner) return s.winner==='D'?10000:-10000;
  const b=s.board, {k,attackers,defenders,pressure,distance,lanes}=situation(b);
  let space=0,open=0,checks=0,blocks=0,ring=0;
  for(const ray of rays[k]) {
    let n=0;
    for(const q of ray) {
      if(b[q]!=='.') break;
      n++;
      if(isEdge(q)) {
        open++;
        if (rays[q].some(line=>corners.includes(line.at(-1)) && line.every(x=>b[x]==='.'))) checks++;
      }
    }
    space+=Math.min(4,n);
    if(n<ray.length && b[ray[n]]==='A') blocks+=1/(n+1);
  }
  for(let i=0;i<b.length;i++) if(b[i]==='A') {
    const d=Math.abs(i%11-k%11)+Math.abs(Math.floor(i/11)-Math.floor(k/11));
    if(d<=4) ring+=5-d;
    if(isEdge(i) && dirsToCorner[i]<=2) ring+=2;
  }
  const peril=!isEdge(k) && (pressure>=3 || (near[k].includes(60) && pressure>=2));
  const goal=lanes ? (s.turn==='D'||lanes>1?5000:230) : 0;
  return 94*(defenders-12)-72*(attackers-24)+goal+18*open+34*checks+
    3*(10-distance)+1.5*space-9*pressure-4*blocks-ring-(peril?100:0);
}
function ranked(s,rng,noise) {
  const sign=s.turn==='A'?-1:1;
  return moves(s).map(move=>{
    const child=advance(s,...move);
    const repeat=child.history.indexOf(child.history.at(-1))<s.history.length;
    const score=sign*evaluate(child)+(child.winner?0:noise*rng()-(repeat?47:0));
    return {move, child, score};
  }).sort((a,b)=>b.score-a.score);
}
// Full-width reply check with alpha cutoffs. Hard also searches forcing
// continuations for the top candidates. Keep the last completed iteration.
export function choose(s,level='normal',rng=Math.random,limit=800) {
  if(s.winner) return null;
  if(level==='easy') {
    const list=moves(s), sign=s.turn==='A'?-1:1;
    let best=-Infinity,ties=[];
    for(const m of list) {
      const value=sign*baseline(advance(s,...m));
      if(value>best) {best=value;ties=[m]}
      else if(value===best) ties.push(m);
    }
    return ties[Math.floor(rng()*ties.length)];
  }
  const hard=level==='hard',sign=s.turn==='A'?-1:1;
  const root=ranked(s,rng,hard?2:12);
  if(!root.length) return null;
  if(root[0].child.winner===s.turn) return root[0].move;
  const deadline=performance.now()+limit;
  let best=root[0].move, top=-Infinity;
  for(const option of root) {
    let floor=Infinity;
    const child=option.child;
    if(child.winner) {option.value=option.score;continue}
    for(const reply of moves(child)) {
      const result=advance(child,...reply);
      floor=Math.min(floor, sign*evaluate(result));
      if(!hard && .2*option.score+.8*floor<top) break;
    }
    option.value=.2*option.score+.8*floor;
    if(option.value>top) {best=option.move;top=option.value}
    if(performance.now()>=deadline) return best;
  }
  if(!hard) return best;
  root.sort((a,b)=>b.value-a.value);
  let deepBest=best, deepTop=-Infinity;
  for (const option of root.slice(0,14)) {
    if(option.value<-3000 || option.child.winner) continue;
    let floor=Infinity;
    // Every immediate opposing win was checked above. Consider the most
    // threatening replies, including exchanges and corner races.
    const replies=ranked(option.child,rng,0).slice(0,12);
    for(const reply of replies) {
      const response=reply.child.winner?null:ranked(reply.child,rng,0)[0];
      const value=response?response.score:-reply.score;
      floor=Math.min(floor,value);
      if(performance.now()>=deadline) return best;
      if(.55*floor+.45*option.value<=deepTop) break;
    }
    const value=.55*floor+.45*option.value;
    if(value>deepTop) {deepTop=value;deepBest=option.move}
  }
  return deepBest;
}
