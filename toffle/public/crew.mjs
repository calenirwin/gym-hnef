// Independent SVG rigs. Every piece keeps its face, kit, rhythm and gaze
// from the opening until capture. Animations are in crew.css.
const ink='#191923';
const path=(d,fill='none',w=0,stroke=ink,extra='')=>`<path d="${d}" fill="${fill}" stroke="${w?stroke:'none'}" stroke-width="${w}" ${extra}/>`;
const oval=(x,y,rx,ry,fill,w=0)=>`<ellipse cx="${x}" cy="${y}" rx="${rx}" ry="${ry}" fill="${fill}" stroke="${ink}" stroke-width="${w}"/>`;
const flip=s=>`<g transform="translate(104 0) scale(-1 1)">${s}</g>`;
const pair=s=>s+flip(s);
const group=(cls,s)=>`<g class="${cls}">${s}</g>`;
const blond=['#794222','#e69a43','#ffe69c'], iron=['#515263','#b6b5bd','#f5eee2'],
      coal=['#211c29','#45313a','#80524a'], copper=['#682421','#bc4320','#fb8837'],
      brown=['#371f24','#714031','#c07648'], flax=['#936044','#edd095','#fff5c2'];
// Identity is based on starting square, never on the current square.
const cast={
  A:[
    ['Brann',copper,'helm','split','scar'],
    ['Skeld',coal,'knot','point','paint'],
    ['Yrsa',blond,'hood','braid','scar'],
    ['Orm',iron,'helm','braided','patch'],
    ['Kjell',brown,'hawk','split','paint'],
    ['Runa',copper,'knot','braid','band'],
    ['Hauk',coal,'helm','point','scar'],
    ['Vigdis',flax,'hood','braid','paint']
  ],
  D:[
    ['Asta',flax,'helm','braid','paint'],
    ['Bryn',coal,'helm','split','scar'],
    ['Sten',blond,'knot','braided','band'],
    ['Siv',brown,'hood','braid','paint'],
    ['Gorm',iron,'helm','point','scar'],
    ['Kara',copper,'knot','braid','scar']
  ],
  K:[['King Eirik',iron,'crown','royal','patch']]
};
const names={
  A:'Brann Skeld Yrsa Orm Kjell Runa Hauk Vigdis Leif Ulf Frida Ask Knut Aud Egil Signe Ivar Torsten Inga Torvald Bjorn Asa Arne Tove'.split(' '),
  D:'Asta Bryn Sten Siv Gorm Kara Freydis Gunnar Askel Embla Ragnar Estrid'.split(' '),
  K:['King Eirik']
};
export const nameOf=(kind,id)=>names[kind][id];
// A few fighters share the same trade, but differ in hair, age and scars.
function features(kind,id){
  const n=cast[kind].length;
  const look=cast[kind][id%n].slice();
  if (id>=n){
    look[1]=[brown,iron,coal,copper,flax,blond][(id*5+Math.floor(id/n))%6];
    look[4]=['scar','patch','paint','band'][(id+Math.floor(id/n))%4];
  }
  return look;
}

function crown() {
  return path('M17 40 12 10 31 21 36 7 45 15 53 -1 65 15 75 7 79 22 96 10 87 41 58 51Z','#ad5926',4)
    +path('M17 34 15 15 31 25 36 11 46 20 53 3 65 19 74 12 78 26 92 16 87 32 61 42Z','#ffc444')
    +path('M20 27 16 16 31 23 36 11 45 19 53 3 51 25 31 30Z','#fff39e')
    + path('M17 37 Q49 21 88 35 L87 43 Q52 33 18 45Z','#ffce55',3)
    + path('M20 38 Q36 31 48 31 M69 31 82 34','none',2,'#fff5ab')
    + path('M46 32 58 16 71 32 59 48Z','#fff39d',3)
    + path('M52 32 58 23 65 32 59 41Z','#126276',2)
    + path('M53 32 59 25 61 32Z','#4dffef')
    + oval(29,37,3,3,'#9a4f1f')+oval(78,36,3,3,'#ac5420');
}
function helmet(style,c,h,def) {
  const [dark,base,light]=c, [shade,hair,tip]=h;
  const metal=def?'#d8e5e7':'#c67842';
  let result='';
  if(style==='crown') return crown();
  if(style==='helm'){
    result=path('M14 49 Q12 12 48 9 Q86 5 90 45 L62 38 21 43Z',dark,5)
      +path('M17 43Q21 11 54 11 Q77 12 82 41 L50 34Z',base)
      +path('M21 34Q30 10 53 13 Q38 17 37 31Z',light)
      +path('M25 26 30 20 36 18 30 26Z','#fff4cf')
      +path('M13 38Q52 23 90 37L90 47Q50 34 14 49Z',metal,4)
      +path('M17 41Q45 30 84 38','none',2,def?'#fffbf1':'#ffc780')
      +path('M43 10Q50 5 56 10Q64 19 63 44L56 51 48 43Q49 19 43 10Z',metal,3)
      +path('M47 11Q52 11 53 32L58 36 55 42 51 41Q52 19 47 11Z',def?'#fcf8e4':'#ffcf71')
      +[22,36,72,83].map((x,i)=>oval(x,[42,38,38,41][i],2.2,2.2,ink)).join('')
      +path('M14 48 24 45 24 66 17 63ZM90 48 83 46 83 64 90 61Z',metal,3);
    if(def)result+=path('M47 10Q39 6 40 2L54 3 62 10Z','#609aae',3);
  } else if(style==='hood'){
    result=path('M13 68Q6 33 18 20L37 10 51 6Q94 12 93 49L88 67 79 45 60 34 31 41 27 57 21 69Z',dark,5)
      +path('M15 52Q13 19 47 10Q76 13 86 34L58 26 28 37 19 55Z',base)
      +path('M19 38Q20 19 46 13L33 24 30 30Z',light)
      +path('M19 56 30 37 57 28Q74 31 85 44L63 33 44 42 46 37 32 42 23 60Z','#ebbd80',2);
  } else {
    if(style==='knot') result+=path('M33 20Q17 1 39 2Q54 -4 56 18L44 24Z',hair,4)
       +path('M28 12Q27 3 40 4L34 11Z',tip)
       +path('M30 20L47 12','none',5,light);
    result+=path(style==='hawk'?'M16 43L25 27 29 35 31 16 41 20 39 7 53 12 62 3 69 14 78 9 83 26 91 40 70 43 46 40Z':'M16 50Q8 30 31 20Q62 3 85 28L81 29 92 45 71 40 62 30 66 40 40 39 27 53Z',shade,4)
      +path('M19 40Q21 19 48 17L46 24 64 13 79 31 53 26 35 35Z',hair)
      +path('M23 34 34 23 45 19 34 29Z',tip)
      +path('M13 38Q53 23 88 36L90 46Q59 36 15 51Z',base,4)
      +path('M17 43Q49 32 82 40L57 39 22 47Z',light)
      +path('M50 39 57 33 64 39 57 46Z','#ffcd6b',2);
  }
  return result;
}

function whiskers(type,h) {
  const [shade,hair,tip]=h;
  if(type==='braid')return pair(
    path('M20 53Q9 62 18 73L13 79 18 85 15 97 27 92 25 84 31 76 27 69 30 64Z',hair,3)
    + path('M18 64 24 60 19 71 26 75 20 82 16 78 20 74Z',tip)
    + path('M16 82 26 83 25 88 17 87Z','#e8b652',2)
  ) +path('M48 72Q55 69 61 72','none',3);
  const royal=type==='royal', split=type==='split';
  return path(royal?'M23 60 35 67 56 66 81 61Q95 68 82 79L83 87 73 85Q69 96 56 100L45 93 34 94 32 86 21 85 22 77Q14 70 23 55Z':
    split?'M25 59 39 69 53 66 74 69 84 60Q91 68 82 79L86 82 66 91 60 87 47 94 41 89 32 90 24 77 18 77Z':
    'M24 59Q29 70 49 66L64 68 84 59Q92 71 78 83L73 81Q72 89 55 96L35 87 34 83 26 84Q15 73 24 56Z',shade,4)
    +path('M24 66Q39 72 57 68L81 65 80 74 74 80 66 77Q70 83 59 89L47 81 44 87 35 81 34 74 29 78Z',hair)
    +path('M33 71 39 75 43 83 36 78Z M62 78 68 74 64 82Z',tip)
    +path('M48 73Q55 67 65 72L61 79 52 78Z',ink)
    +path('M56 65Q46 59 40 65Q35 70 29 68Q34 79 55 70Q70 78 81 67Q74 69 69 64Q64 60 56 65Z',hair,2.6)
    +path('M36 70Q47 61 54 66L47 67Z M58 65Q63 61 71 67L62 66Z',tip)
    +(type==='braided'?path('M47 83Q55 80 64 84L61 94 55 100 49 95Z',hair,2.8)+path('M47 87 64 87 62 93 48 92Z','#dfa044',2):'');
}
function face(kind,id) {
  const [,h,style,beard,mark]=features(kind,id);
  const c=palette(kind),def=kind!=='A',patch=mark==='patch';
  const skin=['#ffbb82','#e69967','#f2ad72','#ffbd88','#b8704d','#f3b67e'][id%6];
  let s=path('M19 62Q5 28 35 20Q91 -1 91 62L96 73 77 75 15 75Z',h[0],4)
    +pair(oval(19,57,8,10,skin,3))
    +path('M21 43Q26 18 58 21Q87 22 86 54Q87 78 57 80Q18 80 21 43Z',skin,4)
    +path('M22 57Q27 68 45 73L58 78 34 74 24 66Z','#bb6045')
    +path('M25 42 43 31 78 35 85 52 63 47 54 51 32 48 26 58Z','#bd604260')
    +oval(32,62,7,3.5,'#cb5f47a3')+oval(77,61.5,6,3,'#cb5f47a3');
  if(mark==='paint')s+=path('M27 49 41 49 30 69 27 65ZM69 48 81 48 72 67 68 64Z',def?'#295871':'#a83025');
  if(mark==='scar')s+=path('M79 41 72 58 74 55 68 69','none',3,'#ae4736')+path('M80 42 75 54','none',1.6,'#ffe2b7');
  if(mark==='band')s+=path('M24 52L83 49 82 57 25 60Z','#53313a');
  s+=whiskers(beard,h)+helmet(style,c,h,def);
  const eye=x=>oval(x,56,6.1,7,ink)+oval(x+1.5,54,2.1,2.1,'#fffbea');
  s+=group('eyes', (patch?'':eye(40))+eye(70));
  s+=group('brows',path('M30 45 47 49M63 49 79 44','none',5.2,h[0]))
    +group('uneasy',path('M30 51Q35 51 46 45 M62 45Q73 51 79 50','none',4.6,h[0]))
    +group('squint',path('M34 56 40 53 46 56 M65 56 70 53 76 56','none',4.2))
    +path('M50 62Q53 56 59 59L62 63 57 66 50 65Z','#d66e49')
    +path('M52 61 56 59 59 61Z','#ffe2ac');
  if(patch)s+=path('M25 43 44 54 58 44','none',4)+path('M28 51Q40 46 51 50Q52 64 41 65Q29 66 28 51Z','#242331',3)+path('M32 52 46 51 35 55Z','#6c6164');
  if(kind==='K')s+=path('M61 48Q72 39 84 43L80 48 61 51Z','#fffbde',2);
  if(beard==='braid')s+=path('M26 65 29 64 31 72 27 71Z','#ffcf63',1.4);
  return s;
}

function palette(kind){
  return kind==='A'?['#791423','#e02b22','#ff6442']:['#123b6d','#117ab8','#73d3ed'];
}
function axe() {
  return path('M16 46 21 43 29 99 22 102Z','#975539',3.6)
    +path('M16 48 6 45Q-5 58 5 73L19 63 28 63 25 49Z','#6a7282',3.7)
    +path('M7 47Q0 55 6 70L13 65 7 57Z','#e3eff0')
    +path('M7 47 21 50 23 53 7 55Z','#fff7da')
    +path('M17 58 22 47 25 61Z','#392c35')
    +path('M20 91 26 89 28 95 21 96Z','#e9a545',2);
}
function sword() {
  return path('M16 98 8 51 14 32 23 49 23 94Z','#aab4c4',3.6)
    +path('M11 52 14 38 19 73Z','#f1ffff')
    +path('M6 72 30 67 33 74 8 79Z M15 96 23 92 27 99 19 102Z','#f5c55e',3);
}
function shield(def) {
  return oval(80,82,18,20,def?'#ccd6dc':'#ce8045',4)
   +oval(80,82,14,16,def?'#115787':'#9e2628',2)
   +path('M80 67 93 82 80 97 67 82Z',def?'#4ca6c4':'#f75731')
   +path('M78 66 83 66 83 98 78 98Z',def?'#d6e8e8':'#ffb25a')
   +oval(80,82,6.5,7,'#7e7a77',2.6)+oval(78,80,3,3,'#fff1c9');
}

export function viking(kind,id=0,mirror=false) {
  const king=kind==='K', def=kind!=='A', [dark,base,light]=palette(kind);
  const phase=-((id*1217+kind.charCodeAt(0)*719)%7900);
  const boot=path('M32 87 48 90 47 105 24 105Q21 99 31 96Z','#39242a',4)
    +path('M26 102 33 97 43 98 40 101Z','#966047');
  const body=path('M25 70Q37 59 77 64L88 92 96 101 68 99 39 98 11 102Z',dark,4)
    +path('M33 77 74 78 75 96 31 96Z',base,4)
    +path('M39 88 68 88 67 94 38 94Z','#42272b',2)
    +path('M46 87 57 87 57 95 46 95Z','#e9a34a',2)
    +path('M19 68 37 63 79 62 92 72 81 82 76 77 68 80 54 75 37 81 29 78 20 81Z',king?'#fff3d1':def?'#dde6e4':'#ab7761',3.6)
    +path('M23 76 35 73 32 80 20 93Z',light,2);
  const sash=path('M25 77 16 93 24 90 19 99 30 95 34 78Z M79 74 86 90 92 99 82 97 74 84Z',base,2.5);
  const arm=path('M32 75 36 87 25 93 15 89 16 81Z',dark,3);
  const hand=oval(20,84,8.5,8.2,'#ae6b47',3)+path('M14 83 19 80 24 82','none',2,'#ffcf91');
  return `<svg viewBox="-3 -3 110 114" class="norse n-${kind}" aria-hidden="true" style="--phase:${phase}ms;--pace:${2.6+(id%7)*.22}s" stroke-linecap="round" stroke-linejoin="round">
    <g${mirror?' transform="translate(104 0) scale(-1 1)"':''}>
      ${group('boot',boot)+flip(group('boot back',boot))}
      ${group('breath',body+sash+flip(arm+hand)+arm+
       group('head',face(kind,id))+
       group('weapon',(def?sword():axe())+hand)+
       ((king||[1,3,5].includes(id%6))?'':group('shield',shield(def))))}
      ${group('fright',path('M88 35Q75 53 89 53Q99 52 88 35Z','#91e9f4',2.5))}
    </g>
  </svg>`;
}
