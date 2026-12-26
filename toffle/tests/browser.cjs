// Run with Playwright installed. Use real browser sessions with the same
// room handler and in-memory storage, without creating public rooms.
const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const fs=require('node:fs'),path=require('node:path'),http=require('node:http');
const base=path.resolve(__dirname,'../public');
const types={'.mjs':'text/javascript','.css':'text/css','.svg':'image/svg+xml','.html':'text/html','.webp':'image/webp','.woff':'font/woff','.mp3':'audio/mpeg'};
const server=http.createServer((req,res)=>{
  const file=path.join(base,path.basename(req.url)||'index.html');
  if(!fs.existsSync(file)||!fs.statSync(file).isFile()){res.writeHead(404);res.end();return}
  res.writeHead(200,{'Content-Type':types[path.extname(file)]});
  fs.createReadStream(file).pipe(res);
});
async function run(){
 const {Table}=await import('../rooms.mjs');
 const {start,play}=await import('../public/rules.mjs');
 const {choose}=await import('../public/opponent.mjs');
 const peers=[];
 const table=new Table({storage:{get:()=>null,put:()=>{},setAlarm:()=>{}},blockConcurrencyWhile:cb=>cb(),getWebSockets:()=>peers});
 const browser=await chromium.launch({...(process.env.CHROME?{executablePath:process.env.CHROME}:{}),args:['--no-sandbox']});
 const errors=[];
 const url='http://127.0.0.1:'+server.address().port+'/';
 async function open(width,height,at=url){
   const p=await browser.newPage({viewport:{width,height},reducedMotion:'reduce'});
   p.setDefaultTimeout(5000);
   p.on('pageerror',e=>{console.log(e);errors.push(e)});
   await p.routeWebSocket('wss://toffle-rooms.calen-irwin.workers.dev/**',ws=>{
     const client={readyState:1,send:s=>ws.send(s),close:code=>ws.close({code}),serializeAttachment(a){this.tag=a},deserializeAttachment(){return this.tag}};
     peers.push(client);
     ws.onMessage(s=>table.webSocketMessage(client,s));
     ws.onClose(()=>{client.readyState=3;table.webSocketClose(client)});
   });
   await p.goto(at);await p.waitForSelector('.fighter');
   return p;
 }
 const square=i=>'[data-q="'+i+'"]';
 const click=async(p,...selectors)=>{for(const s of selectors)await p.locator(typeof s==='number'?square(s):s).click()};
 const move=async(p,a,b)=>{await click(p,a,b);await p.waitForSelector('.travelling',{state:'detached'})};
 try{
  let p=await open(390,844);
  assert.equal(await p.locator('.fighter').count(),37);
  assert.equal(await p.locator('.cell').count(),121);
  await click(p,3);assert.ok(await p.locator('.legal').count()>1);
  await p.keyboard.press('Escape');assert.equal(await p.locator('.legal').count(),0);
  await click(p,'#guide');
  for(let i=0;i<9;i++)await click(p,'#next');
  await click(p,'#hint');await p.waitForSelector('.cell.suggest');
  await p.keyboard.press('Escape');
  await move(p,3,2);await p.waitForSelector('#hint:enabled');
  assert.equal(await p.locator('.fighter[data-square="2"]').count(),1);
  await p.reload();await p.waitForSelector('.fighter[data-square="2"]');
  await click(p,'#undo');assert.equal(await p.locator('.fighter[data-square="3"]').count(),1);
  await click(p,'#setup','[data-side="D"]','[data-level="hard"]','#begin');
  await p.waitForSelector('#hint:enabled');
  assert.equal(await p.locator('.cell.last').count(),1);
  assert.equal(await p.locator('.cell.ours').count(),13);
  await click(p,'#level','[data-level="easy"]','#begin');
  assert.equal(await p.locator('#levelName').innerText(),'Easy');
  await click(p,'#setup','[data-mode="local"]','#begin');
  let s=start(),seed=7351;
  const rng=()=>((seed=seed*48271%2147483647)/2147483647);
  while(!s.winner&&s.history.length<150){
    const m=choose(s,s.turn==='D'?'normal':'easy',rng,10000);
    await move(p,...m);s=play(s,...m);
  }
  await p.waitForSelector('#again');
  assert.equal(await p.locator('#title').innerText(),s.winner==='A'?'Raiders win':'Guards win');
  console.log('Full UI game',s.history.length-1,s.reason);
  await click(p,'#again');
  assert.equal(await p.locator('.fighter').count(),37);
  await click(p,'#setup','[data-mode="online"]','[data-side="A"]','#begin');
  await p.waitForSelector('#address');
  const invite=await p.locator('#address').inputValue();
  const guest=await open(1250,800,invite);
  await p.waitForSelector('#panel',{state:'hidden'});
  await move(p,3,2);
  await guest.waitForSelector('.fighter[data-square="2"]');
  await guest.waitForSelector('.cell.ours');
  await move(guest,38,37);
  await p.waitForSelector('.fighter[data-square="37"]');
  await guest.reload();await guest.waitForSelector('.fighter[data-square="37"]');
  await p.waitForSelector('.cell.ours');
  await move(p,2,1);
  await guest.waitForSelector('.fighter[data-square="1"]');
  assert.equal(table.room.log.length,3);
  console.log('Private match, two seats, synchronized and rejoined');
  await guest.close();await p.close();
  p=await open(1024,768);
  for(const [width,height] of [[320,568],[375,667],[390,844],[414,896],[768,1024],[540,720],[600,740],[920,625],[1024,768],[1440,900],[1920,1080],[2260,1600],[844,390],[660,350]]){
    await p.setViewportSize({width,height});
    const boxes=await Promise.all(['header','.status','#stage','.voice','footer'].map(x=>p.locator(x).boundingBox()));
    const [header,status,board,voice,foot]=boxes;
    assert.ok(foot.y+foot.height<=height+.1 && board.y>0 && board.x>=0,JSON.stringify([width,height,boxes]));
    if(width<height)assert.ok(header.y+header.height<status.y+2,JSON.stringify([width,height,boxes]));
    if(height>610||width<height){
      assert.ok(status.y+status.height<=board.y+2 && voice.y>=board.y+board.height-6 && voice.y+voice.height<=foot.y,JSON.stringify([width,height,boxes]));
    }
  }
  console.log('14 viewports and reduced motion');
  assert.deepEqual(errors,[]);
 }finally{await browser.close()}
}
server.listen(0,'127.0.0.1',()=>run().catch(e=>{console.error(e);process.exitCode=1}).finally(()=>server.close()));
