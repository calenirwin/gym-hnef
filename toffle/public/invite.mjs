// The fragment never reaches the portfolio server. A guest claims a seat
// once, then both seats authenticate with their own random device keys.
const uuid=()=>crypto.randomUUID().replaceAll('-','');
export function makeSeat(side) {
  return {room:uuid(),key:uuid(),host:true,side,invite:uuid()};
}
export function readSeat(){
  const match=/^#table=([a-f0-9]{32})(?:\.([a-f0-9]{32}))?$/.exec(location.hash);
  if(!match)return null;
  const [,room,invite]=match;
  try{
    const saved=JSON.parse(localStorage.getItem('toffle.seat.'+room));
    if(saved?.room===room && saved?.key) return saved;
  }catch{}
  return invite?{room,key:uuid(),invite,host:false}:null;
}
export function inviteUrl(seat){
  return location.href.split('#')[0]+'#table='+seat.room+'.'+seat.invite;
}
export function openTable(seat,sync,status) {
  let ws,closed=false,retry,timer,errors=0;
  function connect(){
    status('connecting');
    ws=new WebSocket('wss://toffle-rooms.calen-irwin.workers.dev/'+seat.room);
    timer=setTimeout(()=>{if(ws.readyState!==1)ws.close()},8500);
    ws.onopen=()=>{
      if(closed)return;
      clearTimeout(timer);
      ws.send(JSON.stringify({...seat,type:'hello'}));
    };
    ws.onmessage=e=>{
      if(closed)return;
      const data=JSON.parse(e.data);
      if(data.type!=='sync')return;
      errors=0;
      // A reload of an expired table must not silently create a new game.
      seat.host=false;
      if(data.paired)delete seat.invite;
      try{localStorage.setItem('toffle.seat.'+seat.room,JSON.stringify(seat))}catch{}
      history.replaceState(null,'','#table='+seat.room);
      sync(data);
    };
    ws.onclose=e=>{
      clearTimeout(timer);
      if(closed)return;
      if([4003,4004].includes(e.code))return status('expired');
      if(++errors>4)return status('failed');
      status('connecting');
      retry=setTimeout(connect,700*errors);
    };
  }
  connect();
  return {
    seat,
    send(from,to,ply){
      if(ws.readyState!==1)return false;
      ws.send(JSON.stringify({type:'move',from,to,ply}));
      return true;
    },
    close(){closed=true;clearTimeout(timer);clearTimeout(retry);ws.close()}
  };
}
