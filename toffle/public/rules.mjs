// Copenhagen only. Canonical row-major squares 0..120. Matches hnef's
// copenhagen-experimental-v2 conventions (see tests/parity.mjs).
export const size = 11, throne = 60, corners = [0,10,110,120];
export const side = p => p === 'K' ? 'D' : p;
export const other = s => s === 'A' ? 'D' : 'A';
export const isEdge = i => i < 11 || i >= 110 || i%11 === 0 || i%11 === 10;
export const restricted = i => i === throne || corners.includes(i);
export const coord = i => 'abcdefghijk'[i%11] + (11-Math.floor(i/11));
const squares = Array.from({length:121}, (_,i)=>i);
const edges = squares.filter(isEdge);
const dirs = [-11, -1, 1, 11];
function step(i,d) {
  if ((d===1 && i%11===10) || (d===-1 && i%11===0)) return -1;
  return i+d >= 0 && i+d<121 ? i+d : -1;
}
export const rays = squares.map(i=>dirs.map(d=>{
  const line=[];
  for (let q=step(i,d); q>=0; q=step(q,d)) line.push(q);
  return line;
}));
export const near = rays.map(lines=>lines.map(l=>l[0]).filter(i=>i!==undefined));

export function position(board, turn='A') {
  const cells = Array.from(board);
  return {board:cells, turn, history:[turn+cells.join('')], winner:null, reason:null, last:null};
}
export function start() {
  return position([
    '...AAAAA...','.....A.....','...........','A....D....A',
    'A...DDD...A','AA.DDKDD.AA','A...DDD...A','A....D....A',
    '...........','.....A.....','...AAAAA...'
  ].join(''));
}
export function targets(board,from) {
  const out=[];
  if(!rays[from] || !'ADK'.includes(board[from])) return out;
  for (const ray of rays[from]) {
    for(const q of ray) {
      if (board[q]!=='.') break;
      if (!restricted(q) || board[from]==='K') out.push(q);
    }
  }
  return out;
}
export function legal(s,from,to) {
  return !s.winner && Number.isInteger(from) && Number.isInteger(to) &&
    side(s.board[from])===s.turn && targets(s.board,from).includes(to);
}
export function moves(s) {
  const list=[];
  if(!s.winner) for (const from of squares) {
    if(side(s.board[from])===s.turn) for(const to of targets(s.board,from)) list.push([from,to]);
  }
  return list;
}
function hasMoves(b,team) {
  return squares.some(q=>side(b[q])===team && targets(b,q).length);
}

// The move must close a flank. Moving a backing piece alone never suffices.
function wall(b,team,end,victims) {
  if (!isEdge(end)) return;
  const vertical = end%11===0 || end%11===10;
  const horizontal = end<11 || end>=110;
  for (const d of dirs) {
    if(Math.abs(d)===1 ? !horizontal : !vertical) continue;
    const inward = Math.abs(d)===1 ? (end<11 ? 11:-11) : (end%11===0 ? 1:-1);
    let q=step(end,d);
    const row=[];
    while(q>=0 && !corners.includes(q) && side(b[q])===other(team)) {
      if(side(b[q+inward])!==team) break;
      row.push(q);
      q=step(q,d);
    }
    if(row.length>=2 && (corners.includes(q) || side(b[q])===team)) {
      for(const i of row) if(b[i]!=='K') victims.add(i);
    }
  }
}

// Can any member of the royal party still reach an edge through non-raiders?
export function enclosed(b) {
  const seen = new Uint8Array(121);
  const queue = [];
  for(const i of edges) {
    if(b[i]==='A') continue;
    if(b[i]!=='.') return false;
    queue.push(i);
    seen[i]=1;
  }
  while(queue.length) {
    for (const i of near[queue.pop()]) if(!seen[i] && b[i]!=='A') {
      if(b[i]!=='.') return false;
      seen[i]=1;
      queue.push(i);
    }
  }
  return true;
}

// Permanent-wall test from hnef/engine/forts.py. Start with the king's
// connected room. Even if raiders could occupy every outside square at
// once and repeatedly remove exposed guards, the wall must stay intact.
export function fort(b,k=b.indexOf('K')) {
  if(k<0 || !isEdge(k) || corners.includes(k) || !near[k].some(q=>b[q]==='.')) return false;
  const room=new Set([k]), border=new Set();
  for (const i of room) for(const q of near[i]) {
    if (b[q]==='A' || corners.includes(q)) return false;
    if (b[q]==='D') border.add(q);
    else room.add(q);
  }
  if(!border.size) return false;
  const defenders=new Set(squares.filter(q=>b[q]==='D'));
  while(defenders.size) {
    const attack=squares.map(q=>q===k?'K':defenders.has(q)?'D':room.has(q)||restricted(q)?'.':'A');
    const remove=new Set();
    const hostile=q=>q!==undefined && (restricted(q)||attack[q]==='A');
    for(const q of defenders) for(const n of [0,1]) {
      const a=rays[q][n][0], c=rays[q][3-n][0];
      if(hostile(a)&&hostile(c)&&(attack[a]==='A'||attack[c]==='A')) remove.add(q);
    }
    for(const q of edges) if(attack[q]==='A') wall(attack,'A',q,remove);
    if(!remove.size) return true;
    for(const q of remove) {
      if(border.has(q)) return false;
      defenders.delete(q);
    }
  }
  return false;
}

export function play(s,from,to) {
  if(!legal(s,from,to)) throw new Error('Illegal move');
  return advance(s,from,to);
}
// For the searcher, which has already generated legal actions.
export function advance(s,from,to) {
  const b=s.board.slice(), team=s.turn, turn=other(team);
  const piece=b[from], captures=new Set();
  b[from]='.';
  b[to]=piece;
  for(const ray of rays[to]) {
    if(ray.length<2) continue;
    const victim=ray[0], support=ray[1];
    if (b[victim]!==turn) continue; // a king is never an ordinary victim
    if(side(b[support])===team || corners.includes(support) ||
       (support===throne && (team==='D'||b[support]==='.'))) captures.add(victim);
  }
  const normal=captures.size;
  wall(b,team,to,captures);
  const shieldwall=captures.size>normal;
  const k=b.indexOf('K');
  if(team==='A' && near[k].length===4 && near[k].includes(to) &&
     near[k].every(q=>q===throne || b[q]==='A')) captures.add(k);
  for(const q of captures) b[q]='.';
  const key=turn+b.join('');
  let winner=null,reason=null;
  if(captures.has(k)) {winner='A';reason='king_captured'}
  else if(piece==='K' && corners.includes(to)) {winner='D';reason='king_escaped'}
  else if(fort(b,k)) {winner='D';reason='exit_fort'}
  else if(enclosed(b)) {winner='A';reason='encircled'}
  else if(!hasMoves(b,turn)) {winner=team;reason='no_legal_moves'}
  else {
    let count=1;
    for(let i=s.history.length-2;i>=0;i-=2) if(s.history[i]===key && ++count>=3) {
      winner='A';reason='defender_repetition';break;
    }
  }
  return {board:b, turn, history:s.history.concat(key), winner, reason,
    last:{from,to,piece,captures:[...captures],shieldwall}};
}
export function replay(log) {
  const states=[start()];
  for(const [from,to] of log) states.push(play(states.at(-1),from,to));
  return states;
}
