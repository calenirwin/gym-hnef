import {start,play,side,legal,targets,corners,throne,coord,replay,near} from './rules.mjs';
import {choose,situation} from './opponent.mjs';
import {viking,nameOf} from './crew.mjs';
import {icon,waves,soundscape} from './art.mjs';

import {openTable,readSeat,makeSeat,inviteUrl} from './invite.mjs';
let remote=null,paired=false,connected=false,sending=false,theirStatus='Connecting…';
const $=id=>document.getElementById(id);
const reduced=matchMedia('(prefers-reduced-motion: reduce)');
const levels={easy:'Easy',normal:'Normal',hard:'Hard',local:'Two players'};
const teams={A:'Raiders',D:'Guards'}, kindName={A:'Raider',D:'Guard',K:'King'};
const objectives={A:'Surround the king on all four sides.',D:'Get the king to a corner.'};
const ends={
  king_escaped:'The king reached a corner.',king_captured:'The king was taken.',
  encircled:'The royal guard was cut off from every edge.',
  exit_fort:'The king holds an unbreakable fort.',
  defender_repetition:'The same position appeared three times.',
  no_legal_moves:'No legal moves remain.',draw:'Neither side can finish the fight.'
};
const oneOf=lines=>lines[Math.floor(Math.random()*lines.length)];
document.querySelectorAll('[data-icon]').forEach(el=>el.innerHTML=icon(el.dataset.icon));
waves($('surface'),reduced);
const knock=soundscape($('audio'));
const SAVE='toffle.game.1',PREFS='toffle.options.1';
function read(key) {try{return JSON.parse(localStorage.getItem(key))}catch{return null}}
function store(key,value){try{localStorage.setItem(key,JSON.stringify(value))}catch{}}
let opts={level:'normal',player:'A',tips:true};
const preferences=read(PREFS);
if(preferences && Object.hasOwn(levels,preferences.level) && ['A','D'].includes(preferences.player)){
  opts={level:preferences.level,player:preferences.player,tips:preferences.tips!==false};
}
let states=[start()], cast=[], selected=-1,targetsNow=[],suggestion=-1,focus=3;
let busy=false,worker=null,watchdog,moveTimer,sayTimer,autoTimer,announceTimer,waitingHint=false;
let endedDraw=false;
const cells=[];
const current=()=>states.at(-1);
const human=()=>remote?connected&&paired&&!sending&&current().turn===opts.player:opts.level==='local'||current().turn===opts.player;
const gameOver=()=>!!current().winner||endedDraw;
function save() {
  if(remote)return;
  store(PREFS,opts);
  store(SAVE,{log:states.slice(1).map(s=>[s.last.from,s.last.to]),endedDraw});
}
function restore() {
  const data=read(SAVE);
  if(!Array.isArray(data?.log))return;
  try{states=replay(data.log);endedDraw=data.endedDraw===true}catch{states=[start()]}
}

function say(text,kind='A',id=0,ms=4300) {
  clearTimeout(sayTimer);
  $('speaker').dataset.mood=cast.find(x=>x&&x.kind===kind&&x.id===id)?.node?.dataset.mood||'watch';
  $('speaker').innerHTML=kind?viking(kind,id):'';
  $('speaker').hidden=!kind;
  $('line').textContent=text;
  $('voice').classList.toggle('quiet',!text);
  if(ms) sayTimer=setTimeout(()=>$('voice').classList.add('quiet'),ms);
}
function goal(){
  if(gameOver()) {result();return}
  const team=opts.level==='local'?current().turn:opts.player;
  say(objectives[team],team==='D'?'K':team);
}
function welcome() {
  if(!opts.tips){say('');return}
  if(states.length>2){goal();return}
  const guards=opts.level==='local'?current().turn==='D':opts.player==='D';
  if(guards) say('Clear a path to a corner for me.','K',0,0);
  else say(states.length===1?'Pick a red raider. We move first.':'Keep the king from the corners.','A',0,0);
}
function announce(text){
  clearTimeout(announceTimer);
  announceTimer=setTimeout(()=>{$('announce').textContent=text},15);
}
function makeGrid(){
  for(let r=0;r<11;r++) {
    const row=document.createElement('div');
    row.className='row';row.setAttribute('role','row');
    $('board').append(row);
    for(let c=0;c<11;c++){
      const q=r*11+c,cell=document.createElement('button');
      cell.dataset.q=q;
      cell.setAttribute('role','gridcell');
      cell.className='cell'+(q%2?' dark':'');
      if(corners.includes(q)||q===throne) {
        cell.classList.add('royal');
        if(q===throne)cell.classList.add('throne');
        cell.innerHTML=icon(q===throne?'crown':'corner');
      }
      cell.addEventListener('click',()=>tap(q));
      cell.addEventListener('pointerenter',e=>{
        if(e.pointerType==='mouse' && cell.classList.contains('ours')) cast[q]?.node.classList.add('over');
      });
      cell.addEventListener('pointerleave',()=>cast[q]?.node.classList.remove('over'));
      cells.push(cell);row.append(cell);
    }
  }
}
function place(f,q){
  f.node.style.setProperty('--col',q%11);
  f.node.style.setProperty('--row',Math.floor(q/11));
  f.node.dataset.square=q;
}
function rebuild(){
  let a=0,d=0;
  cast=states[0].board.map((kind,i)=>{
    if(kind==='.')return null;
    const id=kind==='A'?a++:kind==='D'?d++:0;
    return {kind,id,mirror:i%11>5 || i%11===5 && i>60};
  });
  for(let i=1;i<states.length;i++){
    const {from,to,captures}=states[i].last;
    cast[to]=cast[from];cast[from]=null;
    for(const q of captures)cast[q]=null;
  }
  const children=document.createDocumentFragment();
  cast.forEach((f,q)=>{
    if(!f)return;
    const el=document.createElement('div');
    el.className='fighter '+f.kind;
    el.innerHTML=viking(f.kind,f.id,f.mirror);
    f.node=el;
    place(f,q);children.append(el);
  });
  $('figures').replaceChildren(children);
}
function moods() {
  const s=current(),b=s.board;
  const {k,attackers,defenders,pressure,lanes,distance}=situation(b);
  const danger=pressure>=2 || defenders<6 || defenders*2<attackers-6;
  const escape=lanes || (distance<=3 && pressure===0) || attackers<10;
  cast.forEach((f,q)=>{
    if(!f)return;
    const team=side(f.kind),guard=team==='D';
    const exposed=near[q].filter(i=>b[i]!=='.' && side(b[i])!==team).length>=2;
    const close=k>=0 && Math.abs(k%11-q%11)+Math.abs(Math.floor(k/11)-Math.floor(q/11))<=3;
    let mood='watch';
    if((guard?danger:escape) && (close||f.id%3!==1)) mood='fear';
    else if(exposed && (f.kind!=='K' || !escape))mood='fear';
    else if((guard?escape:danger) || s.last?.to===q) mood='bold';
    if(s.last?.captures.length && s.last.to===q)mood='cheer';
    if(s.winner)mood=s.winner===team?'cheer':'fear';
    f.node.dataset.mood=mood;
  });
}

function render(){
  const s=current(),canPlay=human()&&!busy&&!gameOver();
  const {attackers,defenders,k}=situation(s.board);
  for(const [key,team,count] of [['aScore','A',attackers],['dScore','D',defenders+(k>=0?1:0)]]){
    const el=$(key);
    el.querySelector('b').textContent=count;
    el.setAttribute('aria-label',count+' '+teams[team]+(team==='D'&&k>=0?', including the king':''));
    el.classList.toggle('live',s.turn===team);
  }
  $('turn').textContent=endedDraw?'Draw':s.winner?teams[s.winner]+' win':
    remote?(!connected||!paired?theirStatus:human()?'Your move':teams[s.turn]):opts.level==='local'?teams[s.turn]:(human()?'Your move':'Thinking…');
  $('turn').style.setProperty('--team',s.turn==='A'?'var(--rust)':'var(--frost)');
  $('levelName').textContent=remote?'Online':levels[opts.level];
  $('level').title=remote?'Private game':'Difficulty and side';
  $('undo').hidden=$('hint').hidden=!!remote;
  $('undo').disabled=!endedDraw && states.length<=(opts.level!=='local'&&opts.player==='D'?2:1);
  $('hint').disabled=!canPlay||waitingHint;
  cells.forEach((cell,q)=>{
    const f=cast[q],own=f && side(f.kind)===s.turn;
    const ready=canPlay && own,ok=targetsNow.includes(q);
    cell.classList.toggle('ours',!!ready);
    cell.classList.toggle('selected',selected===q);
    cell.classList.toggle('legal',ok);
    cell.classList.toggle('suggest',suggestion===q);
    cell.classList.toggle('last',s.last?.to===q);
    cell.classList.toggle('from',s.last?.from===q);
    let what=f?kindName[f.kind]+' '+nameOf(f.kind,f.id):corners.includes(q)?'Escape corner':q===throne?'Throne':'Empty';
    cell.setAttribute('aria-label',coord(q)+' '+what+(ok?', move here':''));
    cell.setAttribute('aria-selected',String(selected===q));
    cell.tabIndex=q===focus?0:-1;
    if(f){
      f.node.classList.toggle('chosen',q===selected);
      if(!ready)f.node.classList.remove('over');
    }
  });
}
function clearSelection(){selected=suggestion=-1;targetsNow=[]}
function select(q,hint=-1){
  const s=current(), f=cast[q],legalSquares=targets(s.board,q);
  clearSelection();
  if(!legalSquares.length) {
    say('Boxed in. Try another fighter.',f.kind,f.id);
    render();return;
  }
  selected=q;targetsNow=legalSquares;suggestion=hint;
  knock();
  if(hint!==-1)say('Try '+coord(q)+' to '+coord(hint)+'.',f.kind,f.id);
  else if(opts.tips && states.length<3)say('Move in a straight line to any dot.',f.kind,f.id,0);
  else if(f.kind==='K') say(oneOf(['Get me to the coast.','One clear road. That’s all I need.','I can still swing a sword.']),f.kind);
  else if(f.node.dataset.mood==='fear')say(oneOf(['A little help here.','Too many of them.','I should’ve stayed on the ship.']),f.kind,f.id,2300);
  else{
    const lines=f.kind==='A'
      ?['Mine.','Keep up.','See the gap?','With you.','Make it quick.','No loose ends.','On your word.','I’ll take the flank.']
      :['Stand close.','Through the middle.','Still breathing.','Behind me.','Hold fast.','I see a way through.'];
    say(nameOf(f.kind,f.id)+'  “'+(f.id===3&&f.kind==='A'?'One eye’s enough.':lines[f.id%lines.length])+'”',f.kind,f.id,2100);
  }
  render();announce(nameOf(f.kind,f.id)+' selected, '+legalSquares.map(coord).join(', '));
}
function tap(q){
  if(gameOver()){result();return}
  if(remote&&!paired){inviteDialog();return}
  if(busy||!human()||$('panel').open)return;
  focus=q;
  cancelSearch();
  const s=current(),f=cast[q];
  if(targetsNow.includes(q)){
    if(remote){
      sending=remote.send(selected,q,states.length-1);
      clearSelection();render();
    }else commit(selected,q);
    return;
  }
  if(f && side(f.kind)===s.turn && q!==selected){select(q);return}
  if(q===selected){clearSelection();say('');render();return}
  if(f && side(f.kind)!==s.turn) {
    if(f.kind==='K')say('Four sides to take me.','K');
    else say(s.turn==='A'?'You lead the red raiders.':'You lead the blue guard.',s.turn);
  }else if(q===throne || corners.includes(q))say('Only the king can stop here.','K');
  else if(selected!==-1)say('Straight lines. No jumping.',cast[selected].kind,cast[selected].id);
  else if(opts.tips)say('Choose a fighter first.',s.turn);
  render();
}
function reaction(s,f) {
  const {captures,shieldwall,piece}=s.last;
  const {lanes,pressure,defenders}=situation(s.board);
  if(shieldwall)return say('Their shield wall broke.',f.kind,f.id);
  if(lanes && s.turn==='A')return say('I can see the way out.','K');
  if(pressure>=3)return say('Close ranks. Now.','K');
  if(captures.length){
    if(opts.tips && !states.slice(1,-1).some(i=>i.last.captures.length))return say('Trap a fighter between two of yours.',piece,f.id);
    if(piece==='A'&&defenders<7)return say('How many of us are left?','D',4);
    return say(oneOf(['One less.','That one was mine.','Back to the mud.']),f.kind,f.id,2800);
  }
  if(s.history.slice(0,-1).includes(s.history.at(-1)))return say('Third time here, we lose.','K');
  if(piece==='K')return say(oneOf(['Steel at my back. Good.','Keep that lane open.','Walk with me.']),'K',0,2500);
  if(opts.tips&&states.length===3)return say(s.turn==='A'?'Stop the king reaching a corner.':'The king escapes at a corner.',s.turn==='A'?'A':'K');
  if(opts.tips&&states.length===5)return say('Flank an enemy on two sides to take them.',s.turn);
  if(opts.tips&&states.length===7)return say('The king takes four sides to capture.','K');
  if(pressure>=2 && states.length%3===1)return say('They’re closing in.','D',2);
  if(states.length%12===0)return say(oneOf(['Hold the line.','No songs until we’re home.','I miss dry land.']),'K');
  if(states.length<3 && opts.tips && human())welcome();
  else if(states.length<3)say('');
}
function commit(from,to) {
  const s=current();
  if(!legal(s,from,to)||busy)return;
  const next=play(s,from,to),f=cast[from];
  clearSelection();busy=true;
  states.push(next);save();
  cast[from]=null;cast[to]=f;
  const out=[];
  for(const q of next.last.captures) {
    const victim=cast[q];victim.node.dataset.mood='fear';
    victim.node.classList.add('taken');out.push(victim.node);cast[q]=null;
  }
  f.node.classList.remove('over','chosen');
  f.node.classList.add('travelling');
  place(f,to);render();
  announce(nameOf(f.kind,f.id)+' from '+coord(from)+' to '+coord(to)+(out.length?', captured '+out.length:''));
  moveTimer=setTimeout(()=>{
    f.node.classList.remove('travelling');knock(out.length>0);
    for(const el of out)el.remove();
    busy=false;moods();render();
    if(gameOver()){
      say(ends[next.reason],next.winner==='D'?'K':'A');
      autoTimer=setTimeout(()=>{if(!$('panel').open)result()},reduced.matches?100:900);
    }else{
      reaction(next,f);
      schedule();
    }
  },reduced.matches?10:out.length?740:420);
}
function cancelSearch(){
  clearTimeout(watchdog);clearTimeout(autoTimer);
  worker?.terminate();worker=null;waitingHint=false;
}
function search(hint=false) {
  cancelSearch();
  if(busy||gameOver()||human()!==hint)return;
  const s=current(),level=hint?'hard':opts.level;
  waitingHint=hint;render();
  let done=false;
  function complete(move){
    if(done || s!==current())return;
    done=true;cancelSearch();
    if(!move || !legal(s,...move))move=choose(s,'easy');
    if(hint)select(...move);
    else commit(...move);
  }
  const fallback=()=>{if(!done && s===current())complete(choose(s,'easy'))};
  try{
    worker=new Worker(new URL('./think.mjs',import.meta.url),{type:'module'});
    worker.onmessage=e=>complete(e.data);
    worker.onerror=fallback;worker.postMessage({state:s,level});
    watchdog=setTimeout(fallback,4500);
  }catch{fallback()}
}
function schedule(){
  if(!remote&&!gameOver()&&!human()&&!busy&&!worker&&!$('panel').open){
    clearTimeout(autoTimer);
    autoTimer=setTimeout(()=>search(),reduced.matches?40:460);
  }
}
function resetMotion(){
  cancelSearch();clearTimeout(moveTimer);busy=false;clearSelection();
}
function refresh(){
  rebuild();moods();render();save();schedule();
}
function undo(){
  if(remote||$('undo').disabled)return;
  resetMotion();
  if(endedDraw)endedDraw=false;
  else {
    states.pop();
    if(!human() && states.length>1) states.pop();
  }
  refresh();say('');announce('Move undone.');
}
$('board').addEventListener('keydown',e=>{
  const step={ArrowUp:-11,ArrowDown:11,ArrowLeft:-1,ArrowRight:1}[e.key];
  if(!step)return;
  e.preventDefault();
  const q=+e.target.dataset.q, next=q+step;
  if(!near[q]?.includes(next))return;
  cells[focus].tabIndex=-1;focus=next;cells[next].tabIndex=0;cells[next].focus();
});
document.addEventListener('keydown',e=>{
  if($('panel').open)return;
  if(e.key==='Escape'){clearSelection();say('');render()}
  if(e.key==='?' && !e.metaKey)guide();
  if((e.ctrlKey||e.metaKey)&&e.key==='z'){e.preventDefault();undo()}
});
$('turn').onclick=goal;
$('hint').onclick=()=>search(true);
$('undo').onclick=undo;
$('level').onclick=()=>remote?inviteDialog():settings(true);
$('setup').onclick=()=>remote?leaveDialog():settings(false);
$('guide').onclick=()=>guide();
restore();makeGrid();rebuild();moods();render();
if(gameOver())say(ends[current().reason||'draw'],null,0,0);
else welcome();
const panel=$('panel');
function show(title,body) {
  cancelSearch();
  $('sheet').innerHTML=`<h2 id="title">${title}</h2><button class="round" aria-label="Close" id="close">${icon('close')}</button>`+body;
  $('close').onclick=()=>panel.close();
  if(!panel.open) panel.showModal();
  panel.scrollTop=0;
}
panel.addEventListener('click',e=>{if(e.target===panel)panel.close()});
panel.addEventListener('close',()=>{render();schedule()});
function settings(edit,draft={...opts}){
  const {level,player,tips}=draft;
  const online=level==='online',local=level==='local', progress=states.length>1&&!gameOver();
  const restart=!edit||gameOver()||player!==opts.player||local!==(opts.level==='local');
  const choice=(group,key,text,active)=>`<button data-${group}="${key}" aria-pressed="${active}">${text}</button>`;
  show(edit?'Game settings':'New game',`
   <fieldset><legend>Opponent</legend><div class="picks">
   ${choice('mode','solo','Computer',!local&&!online)}${choice('mode','local','Pass & play',local)}${choice('mode','online','Invite',online)}
   </div></fieldset>
   ${local?'':`<fieldset><legend>Your side</legend><div class="picks" id="sides">
    ${choice('side','A',viking('A',0)+'Raiders',player==='A')}
    ${choice('side','D',viking('K',0,true)+'Guards',player==='D')}
   </div><p id="sideHelp">${objectives[player]}</p></fieldset>
   ${online?'':`<fieldset><legend>Difficulty</legend><div class="picks">
     ${['easy','normal','hard'].map(key=>choice('level',key,levels[key],level===key)).join('')}
   </div></fieldset>`}`}
   <label>Show tips<input type="checkbox" id="tips" ${tips?'checked':''}></label>
   <button class="prime" id="begin">${online?'Create invite':restart?(progress?'Restart game':'Play'):'Resume game'}</button>
   ${edit&&progress&&!online?'<button class="quietButton" id="draw">Declare a dead position</button>':''}`);
  for(const [attr,prop] of [['side','player'],['level','level'],['mode','level']]){
    panel.querySelectorAll('[data-'+attr+']').forEach(el=>el.onclick=()=>{
      const value=el.dataset[attr];
      draft[prop]=value==='solo'?(['local','online'].includes(draft.level)?'normal':draft.level):value;
      settings(edit,draft);
      panel.querySelector('[data-'+attr+'="'+value+'"]')?.focus({preventScroll:true});
    });
  }
  $('tips').onchange=e=>{draft.tips=e.target.checked};
  $('begin').onclick=()=>{
    if(online){opts.tips=draft.tips;join(makeSeat(draft.player));return}
    opts=draft;
    if(restart) fresh();
    else{
      clearSelection();render();save();panel.close();
      if(!opts.tips)say('');else if(states.length<=2)welcome();
    }
  };
  if($('draw'))$('draw').onclick=()=>{
    show('Call a draw?',`<p>Only if neither side can win with the pieces left. ${opts.level==='local'?'Both players must agree.':''}</p><button id="agree" class="prime">End in a draw</button><button id="back" class="secondary">Keep playing</button>`);
    $('back').onclick=()=>panel.close();
    $('agree').onclick=()=>{resetMotion();endedDraw=true;refresh();result()};
  };
}
function fresh(){
  resetMotion();states=[start()];endedDraw=false;focus=3;
  panel.close();refresh();welcome();
}
function result(){
  const s=current(),title=endedDraw?'Draw':teams[s.winner]+' win';
  show(title,`<div class="summary" data-mood="cheer">
    ${endedDraw?'':viking(s.winner==='D'?'K':'A',0)}
    <p>${ends[endedDraw?'draw':s.reason]}</p></div>
    <button class="prime" id="again">${icon('retry')} Play again</button>
    <button class="secondary" id="change">New game</button>`);
  if(remote){
    $('again').textContent='View board';$('again').onclick=()=>panel.close();
    $('change').onclick=()=>leaveDialog();return;
  }
  $('again').onclick=fresh;
  $('change').onclick=()=>settings(false);
}
const tutorials=[
  ['The king’s escape','Raiders in red move first. Get the king to a marked corner as the blue guard, or stop him as the raiders.',['X...X','.DKD.','.A.A.']],
  ['Movement','Slide one fighter any distance in a straight line. No diagonals or jumps. Pick a fighter, then a dot.',['..o..','ooAoo','..o..']],
  ['Capture','Close a trap on opposite sides. You can safely step between two enemies yourself. The king can take fighters too.',['.....','.ADa.','.....']],
  ['The king','Surround him on four sides, or three beside the throne. You can’t capture him on an edge.',['..A..','.AKa.','..A..']],
  ['Throne and corners','Only the king can stop on these squares. Anyone may cross an empty throne. A corner or empty throne can complete a trap.',['XDa..','...T.','.....']],
  ['Shield wall','Bracket a row of at least two enemies on the edge with a final move at either end. Back every target. A corner can bracket. The king survives.',['aDDDA','.AAA.','.....']],
  ['Exit fort','A mobile king on the edge wins inside an unbreakable fort. Toffle recognises proven permanent walls.',['.DK.D','..DD.','A...A']],
  ['Siege','Raiders win by cutting every guard and the king off from all edges, or on the third occurrence of a position with the same turn.',['.AAA.','ADKDA','.AAA.']],
  ['Last stand','A side with no moves loses. If neither side can win, call a draw in game settings.',['.A.A.','ADKDA','.A.A.']]
];
function guide(i=0){
  const [name,text,rows]=tutorials[i];
  const squares=[...rows.join('')].map(ch=>{
    const type=ch.toUpperCase();
    const style='XT'.includes(type)?'goal':ch==='o'?'dot':ch==='a'?'glow':'';
    const token=type==='X'?icon('corner'):type==='T'?icon('crown'):'ADK'.includes(type)?viking(type,0):'';
    return `<div class="${style}">${token}</div>`;
  }).join('');
  show(name,`<div class="lesson" aria-hidden="true">${squares}</div><div class="lessonText"><p>${text}</p></div>
    <div class="legend"><button id="prev" class="round" aria-label="Previous lesson" ${!i?'disabled':''}>${icon('prev')}</button>
    <div class="dots">${tutorials.map((_,j)=>`<i class="${i===j?'on':''}"></i>`).join('')}</div>
    <button id="next" class="prime">${i===tutorials.length-1?'Play':'Next'}</button></div>
    <a class="quietButton" href="https://aagenielsen.dk/copenhagen_rules.php" target="_blank" rel="noopener noreferrer">Copenhagen rules</a>`);
  $('prev').onclick=()=>guide(i-1);
  $('next').onclick=()=>i===tutorials.length-1?panel.close():guide(i+1);
  if(i)$('next').focus({preventScroll:true});
}
function inviteDialog() {
  const waiting=connected&&!paired;
  const title=waiting?'Invite a friend':connected?'Private game':theirStatus;
  show(title,`<div class="summary">
    ${viking(opts.player==='D'?'K':'A')}
    <p>${waiting?'Share this link to fill the other seat.':connected?'You lead the '+teams[opts.player].toLowerCase()+'.':
        theirStatus==='Invite unavailable'?'This seat is taken or the game has expired.':'You can return to your saved game.'}</p>
    </div>
    ${waiting?'<input id="address" aria-label="Invitation link" readonly><button class="prime" id="copy">Copy link</button>':''}
    <p class="description" id="roomInfo">Private games expire after 24 hours without a move.</p>
    <button class="secondary" id="leave">Leave table</button>`);
  $('leave').onclick=leaveDialog;
  if(waiting){
    const url=inviteUrl(remote.seat);
    $('address').value=url;
    $('address').onclick=()=>$('address').select();
    $('copy').onclick=async()=>{
      try{await navigator.clipboard.writeText(url);if($('copy'))$('copy').textContent='Copied'}
      catch{$('address')?.select();if($('copy'))$('copy').textContent='Select and copy the link'}
    };
  }
}
function leaveDialog(){
  show('Leave this table?',`<p>Return to the game saved on this device.</p>
    <button class="prime" id="returnGame">Leave table</button>
    <button class="secondary" id="stay">Stay</button>`);
  $('stay').onclick=()=>panel.close();
  $('returnGame').onclick=()=>{
    remote.close();history.replaceState(null,'',location.pathname);
    location.reload();
  };
}
function join(seat){
  resetMotion();states=[start()];endedDraw=false;
  opts={player:seat.side||'D',level:'online',tips:opts.tips};
  panel.close();rebuild();moods();say('');connected=false;paired=false;
  remote=openTable(seat,({you,log,online,paired:now})=>{
    const first=!connected, newlyPaired=now&&!paired;
    connected=true;paired=now;opts.player=you;sending=false;
    theirStatus=paired?'Online':'Waiting…';
    if(!busy && log.length===states.length && legal(current(),...log.at(-1))) {
      commit(...log.at(-1));
    }else if(first || log.length!==states.length-1){
      resetMotion();states=replay(log);rebuild();moods();
    }
    render();
    if(!paired){inviteDialog();return}
    if($('roomInfo'))panel.close();
    if(gameOver()&&!busy){result();return}
    if(first||newlyPaired){
      if(opts.tips)goal();else say('You lead the '+teams[you].toLowerCase()+'.',you);
    }else if(!online)say('Your opponent is offline.',null);
  },status=>{
    connected=false;sending=false;
    theirStatus=status==='expired'?'Invite unavailable':status==='failed'?'Connection lost':'Connecting…';
    if(status!=='connecting')inviteDialog();
    render();
  });
  render();
}
const seat=readSeat();
if(seat)join(seat);else schedule();
