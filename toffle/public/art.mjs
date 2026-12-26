const paths={
 mute:'M11 4 5.5 9H2v6h3.5l5.5 5zM16 9l6 6m0-6-6 6',
 sound:'M11 4 5.5 9H2v6h3.5l5.5 5zM15 8Q19 12 15 16M18 4Q25 12 18 20',
 book:'M12 6Q8 3 2 5v14q6-2 10 1 4-3 10-1V5q-6-2-10 1v14',
 new:'M4 12H20M12 4v16',
 undo:'M9 5 3 11l6 6M3 11h11q7 0 7 5v3',
 bulb:'M9 17v-1c0-3-4-3.6-4-8a7 7 0 1 1 14 0c0 4.4-4 5-4 8v1ZM10 21H14M9 8q.3-2.5 3-3',
 sliders:'M3 7H6m4 0h11M3 17h11m4 0h3M10 7a2.5 2.5 0 1 1-5 0 2.5 2.5 0 1 1 5 0M19 17a2.5 2.5 0 1 1-5 0 2.5 2.5 0 1 1 5 0',
 down:'M5 9l7 7 7-7',
 close:'M5 5l14 14M19 5 5 19',
 prev:'M16 5l-7 7 7 7',
 next:'M8 5l7 7-7 7',
 axe:'M5 4l15 17M19 4 4 21M9 7Q6 10 3 10L2 4 7 2ZM15 7q3 3 6 3l1-6-5-2Z',
 defend:'M12 2Q7 5 3 5v6q0 6 9 11 9-5 9-11V5q-4 0-9-3ZM12 7v10M8 10h8',
 corner:'M12 2 22 12 12 22 2 12ZM12 7v10l-4-4m4 4 4-4M8 11l4-4 4 4',
 crown:'M5 16 3 6l5 4 4-7 4 7 5-4-2 10ZM6 20h12',
 helm:'M12 2v20M4 18 2 12 12 4 22 12 20 18M3 16l9-4 9 4',
 check:'M4 12l5 5L20 6',
 retry:'M4 5v6h6M4 11a8 8 0 1 1 2 7',
 link:'M9 15l6-6m-4-2 3-3a4 4 0 1 1 6 6l-3 3M7 11l-3 3a4 4 0 0 0 6 6l3-3'
};
export function icon(name) {
  return `<svg class="icon" aria-hidden="true" viewBox="0 0 24 24" stroke="currentColor" fill="none" stroke-width="${name==='corner'?1.35:1.85}" stroke-linecap="round" stroke-linejoin="round"><path d="${paths[name]}"/></svg>`;
}
export function waves(canvas,reduced) {
  const ctx=canvas.getContext('2d');
  if(!ctx) return;
  const points=Array.from({length:94},()=>[Math.random(),Math.random(),Math.random(),Math.random()*Math.PI*2]);
  let last=0,frame;
  function resize(){
    canvas.width=Math.min(2200,innerWidth*devicePixelRatio);
    canvas.height=Math.round(canvas.width/innerWidth*innerHeight);
  }
  function draw(t) {
    frame=requestAnimationFrame(draw);
    if(t-last<48)return;
    last=t;
    const w=canvas.width,h=canvas.height;
    ctx.clearRect(0,0,w,h);
    for(const [x,y,f,a] of points) {
      const swell=Math.sin(t*.0013+a),shine=.5+.5*Math.sin(t*.0017+a);
      const dy=y*y;
      const px=w*(x+.013*Math.cos(t*.00076+a)),py=h*(.364+.456*dy+.012*swell*dy);
      const span=(.003+.023*dy)*w*(f+.12)*shine;
      ctx.beginPath();ctx.moveTo(px-span,py+1);ctx.quadraticCurveTo(px,py-1-3*dy,px+span,py+dy);
      ctx.lineWidth=.3+1.1*dy;
      ctx.strokeStyle=`rgba(${y<.25?'255,226,166':'174,216,224'},${shine*shine*.15})`;
      ctx.stroke();
    }
  }
  function schedule(){
    cancelAnimationFrame(frame);
    if(!reduced.matches&&!document.hidden) frame=requestAnimationFrame(draw);
    else ctx.clearRect(0,0,canvas.width,canvas.height);
  }
  resize();schedule();
  window.addEventListener('resize',resize);
  reduced.addEventListener('change',schedule);
  document.addEventListener('visibilitychange',schedule);
}

export function soundscape(toggle) {
  const sea=new Audio();
  sea.preload='none';sea.src='./tide.mp3';sea.loop=true;sea.volume=.32;
  let ctx,playing=false;
  function indicate(){
    toggle.innerHTML=icon(playing?'sound':'mute');
    toggle.setAttribute('aria-pressed',String(playing));
    toggle.title=playing?'Mute sea sounds':'Play sea sounds';
  }
  function resume(){
    sea.play().catch(()=>{playing=false;indicate()});
  }
  toggle.onclick=()=>{
    playing=!playing;
    if(playing) {
      if(!ctx && window.AudioContext) ctx=new AudioContext();
      ctx?.resume();
      resume();
    } else sea.pause();
    indicate();
  };
  document.addEventListener('visibilitychange',()=>{
    if(document.hidden) sea.pause(); else if(playing) resume();
  });
  // Small wooden taps. The resonances decay separately.
  return (heavy=false)=>{
    if(!ctx || !playing || document.hidden) return;
    const t=ctx.currentTime;
    for (const [hz,v,len] of [[215,.16,.12],[462,.085,.063],[1305,.04,.023]]) {
      const osc=ctx.createOscillator(),g=ctx.createGain();
      osc.frequency.value=hz*(heavy?.73:1)*(1+Math.random()*.045);
      g.gain.setValueAtTime(.001,t);g.gain.exponentialRampToValueAtTime(v,t+.002);
      g.gain.exponentialRampToValueAtTime(.0001,t+len);
      osc.connect(g).connect(ctx.destination);osc.start(t);osc.stop(t+len+.005);
    }
  };
}
