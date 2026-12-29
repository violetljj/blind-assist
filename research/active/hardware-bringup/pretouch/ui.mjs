import {config,BASE,MODELS,NAMES,PARTS,SCENES,RATE,LIMITS,headAt,railZ,body} from './model.mjs';
import {run,latest,suite,summarize,VERSION,TARGET} from './lab.mjs';
import {forkExample} from './fork.mjs';
import {stage,sections} from './view.mjs';

const $=id=>document.getElementById(id);
const sec=t=>t.toFixed(2)+' s';
const signed=n=>(n>0?'+':'')+n;
const opt=(v,t)=>new Option(t,String(v));
const names={timely:'及时',late:'迟报',miss:'漏报',false:'误报',quiet:'未报'};
const tone={timely:'ok',late:'warn',miss:'bad',false:'bad',quiet:''};
const hints=[
  '把头模移回中线，比较两次回波与判定。只有 C 收到头位观测。',
  '胸口和横杆都不变。试试右移 8 cm，观察 B 是否改变判断。',
  '同一侧伸出物，改变高度，看看接触的是头、肩还是都没有。',
  '有深度回波，未必会接触。试试降低高度。',
  '窄杆可能落在采样线之间。切换到理想采样作对照。',
  '剩 90 cm 时开始向侧面移头；C 不知道下一刻会做什么。',
  '进入深檐后，头模向中间回位。能看到前缘，不等于能看到下方的檐面。',
  '横杆离开视野后，试试把点记忆从 0 提到 800 ms，查看断报。'
];
let trial,t=0,raf=0,selected=0,custom=false,lastFrame=null,lastTick=0,playing=false;
let viewer;
try{
  viewer=stage($('scene'));
}catch(err){
  console.warn('3D unavailable:',err);
  const c=$('scene');c.replaceWith(c.cloneNode());
  viewer=sections($('scene'));$('fallback').hidden=false;$('cone').hidden=true;
  for(const b of $('views').children)b.hidden=['iso','top'].includes(b.dataset.v);
  $('views').querySelector('[data-v=front]').setAttribute('aria-pressed','true');
}
const depth=$('depth'),dc=depth.getContext('2d');
function pixels(frame){
  if(lastFrame===frame)return;
  lastFrame=frame;
  const cols=frame?.cols??96,rows=frame?.rows??64;
  depth.width=cols;depth.height=rows;
  depth.style.aspectRatio='1.5';
  const pic=dc.createImageData(cols,rows);
  dc.fillStyle='#071216';dc.fillRect(0,0,cols,rows);
  const data=pic.data;
  for(let i=0;i<data.length;i+=4){data[i]=6;data[i+1]=18;data[i+2]=23;data[i+3]=255}
  for(const p of frame?.points??[]){
    const i=p.pixel*4,v=Math.max(0,Math.min(1,p.d/300));
    data[i]=251-v*150;data[i+1]=175+v*48;data[i+2]=80+v*143;
  }
  dc.putImageData(pic,0,0);
  $('dims').textContent=frame?cols+' × '+rows:'—';
  $('signal').textContent=!frame?'等待首帧':frame.count?frame.count+' 个回波':'无有效回波';
  $('age').textContent=frame?sec(frame.time):'—';
}
function pause(){
  cancelAnimationFrame(raf);playing=false;$('play').textContent='播放';
}
let selectedModel='C',lastSection=null;
function drawSection(frame){
  if(lastSection===frame)return;
  lastSection=frame;
  const ctx=$('section').getContext('2d'),{height,hold}=trial.config;
  const sx=x=>180+x*2.57,sy=y=>26+(height-y)*2.57;
  ctx.fillStyle='#081419';ctx.fillRect(0,0,360,248);
  ctx.strokeStyle='#1d333d';ctx.lineWidth=1;ctx.beginPath();
  for(let x=-60;x<=60;x+=10){ctx.moveTo(sx(x),0);ctx.lineTo(sx(x),248)}
  for(let y=-10;y<=80;y+=10){ctx.moveTo(0,sy(height-y));ctx.lineTo(360,sy(height-y))}
  ctx.stroke();
  if(frame){
    const offset=selectedModel==='C'?frame.pose:0;
    ctx.fillStyle='#255451';ctx.strokeStyle='#69ebcf';ctx.lineWidth=2;
    if(selectedModel==='A'){
      ctx.fillRect(sx(-26),sy(height),52*2.57,80*2.57);
      ctx.strokeRect(sx(-26),sy(height),52*2.57,80*2.57);
    }else{
      for(const {p,r} of body(height,offset).reverse()){
        ctx.beginPath();ctx.ellipse(sx(p[0]),sy(p[1]),2.57*r[0],2.57*r[1],0,0,Math.PI*2);ctx.fill();ctx.stroke();
      }
    }
    for(const f of trial.frames){
      if(f.time>frame.time)break;
      if(f.time<frame.time-hold/1000-1e-8)continue;
      ctx.fillStyle=f===frame?'#ffbe65':'#876035';
      for(const p of f.points)ctx.fillRect(sx(p.x)-1.8,sy(p.y)-1.8,3.6,3.6);
    }
  }
  $('sectionNote').textContent=NAMES[selectedModel];
}
for(const b of $('models').children)b.onclick=()=>{
  selectedModel=b.textContent;
  for(const k of $('models').children)k.setAttribute('aria-pressed',k===b);
  lastSection=undefined;drawSection(latest(trial,t));
};
function paint(){
  const {hit,config:c,duration}=trial;
  const frame=latest(trial,t);
  viewer.paint(trial,t,$('cone').getAttribute('aria-pressed')==='true');
  $('clock').textContent=t.toFixed(2)+' / '+sec(duration);
  $('seek').value=t;
  const contact=hit&&Math.abs(t-hit.time)<1e-7;
  $('phase').textContent=contact?'首次接触':hit&&t>hit.time?'假设穿透 · 不计分':railZ(c,t)<0?'越过前缘':'距障碍前缘 · 轨道';
  $('distance').textContent=signed(+(railZ(c,t)/100).toFixed(2))+' m';
  $('poseNow').textContent='头模 '+signed(+headAt(c,t).toFixed(1))+' cm　/　C 读数 '+(frame?signed(+frame.pose.toFixed(1))+' cm':'—');
  pixels(frame);drawSection(frame);
  for(const k of MODELS){
    const p=frame?.predictions[k],live=$('live'+k);
    live.textContent=!p?'等待':p.alarm?PARTS[p.part]+'预警':frame.count?'未触发':'无回波';
    live.className=p?.alarm?'on':'';
    $('needle'+k).style.left=(100*t/duration)+'%';
  }
}
function step(now) {
  if(!playing)return;
  const next=Math.min(trial.duration,t+Math.max(0,now-lastTick)*Number($('rate').value)/1000);
  const stop=trial.hit?.time;
  lastTick=now;
  if(stop!=null&&t<stop-1e-7&&next>=stop){t=stop;pause()}
  else t=next;
  if(t>=trial.duration)pause();
  paint();if(playing)raf=requestAnimationFrame(step);
}
function play(){
  if(playing){pause();return}
  if(t>=trial.duration-.001)t=0;
  playing=true;$('play').textContent='暂停';lastTick=performance.now();raf=requestAnimationFrame(step);
}
function seek(to){
  pause();t=Math.min(trial.duration,Math.max(0,to));
  if(trial.hit && Math.abs(t-trial.hit.time)<=.0005)t=trial.hit.time;
  paint();
}
function bars(){
  const {hit,results,frames,duration}=trial;
  const pct=v=>Math.min(100,100*v/duration)+'%';
  $('stripes').replaceChildren();
  for(const k of MODELS){
    const line=document.createElement('div');line.className='stripe';
    const r=results[k];
    const outcome=names[r.outcome],extra=r.lost?' · 首次接触前发生过断报':'';
    line.innerHTML='<span class="tp"><b>'+k+'</b>'+NAMES[k]+'<small id="live'+k+'"></small></span>'+
      '<div class="track"><u id="needle'+k+'"></u></div>'+
      '<span class="result '+tone[r.outcome]+'">'+(r.lead==null?outcome:sec(r.lead))+(r.lost?' 断':'')+'</span>';
    line.title=outcome+(r.first!==null?' · 首报 '+sec(r.first):'')+extra;
    const track=line.querySelector('.track');
    const marker=(tag,start,end)=>{
      const e=document.createElement(tag);e.style.left=pct(start);
      if(end!=null)e.style.width=pct(end-start);
      track.append(e);
    };
    let start=null;
    for(const f of frames){
      if(f.predictions[k].alarm){if(start===null)start=f.now}
      else if(start!==null){marker('i',start,f.now);start=null}
    }
    if(start!==null)marker('i',start,duration);
    if(hit){marker('b',hit.time);marker('em',hit.time,duration)}
    track.onclick=e=>seek((e.clientX-track.getBoundingClientRect().left)/track.clientWidth*duration);
    $('stripes').append(line);
  }
}
const controls=[
 ['shift','头部横移','cm'],['edge','杆端距中线','cm'],['level','杆中心高度','cm'],['speed','移动速度','cm/s'],
 ['height','假人身高','cm'],['thick','障碍厚度（竖向）','cm'],['depth','沿路纵深','cm'],
 ['pitch','镜头仰角','°'],['delay','端到端模拟延迟','ms'],['hold','点记忆时长','ms'],['seed','随机种子','']
];
for(const [i,[key,label]] of controls.entries()){
  const [min,max]=LIMITS[key];
  const node=document.createElement('label');node.className='slider';
  node.innerHTML='<div>'+label+'<output id="v-'+key+'"></output></div>'+
    '<input type="range" aria-label="'+label+'" min="'+min+'" max="'+(key==='seed'?1000:max)+'" id="p-'+key+'">';
  node.querySelector('input').oninput=e=>adjust({[key]:+e.target.value});
  $(i<4?'sliders':'extras').append(node);
}
function rebuild(c,time){
  pause();trial=run(c);lastFrame=undefined;lastSection=undefined;
  $('swap').hidden=true;
  t=Math.min(trial.duration,time??Math.max(0,(310-100)/c.speed));
  $('preset').value=custom?'custom':String(selected);
  $('hint').textContent=custom?'自定义场景。向右为正，杆从右侧伸出。切换预设可恢复默认。':hints[selected];
  for(const [key,,unit] of controls){
    const slider=$('p-'+key);
    if(key==='seed')slider.max=Math.max(1000,c.seed);
    slider.value=c[key];$('v-'+key).textContent=c[key]+' '+unit;
  }
  $('motion').value=c.motion;$('sensor').value=c.sensor;
  $('center').setAttribute('aria-pressed',c.motion==='fixed'&&c.shift===0);
  $('lean').setAttribute('aria-pressed',c.motion==='fixed'&&c.shift===8);
  $('seek').max=trial.duration;
  const {hit,results,validFrames}=trial;
  $('jump').disabled=!hit;
  $('truth').textContent=hit?PARTS[hit.part]+'接触':'未发生接触';
  $('hitTime').textContent=hit?sec(hit.time):'—';
  for(const id of ['truth','hitTime'])$(id).classList.toggle('hit',!!hit);
  const r=results.C;
  $('comment').textContent=(!validFrames?'整趟无回波。':'')+'C · '+names[r.outcome]+(r.first!=null?'，首次输出 '+sec(r.first):'')+
    (r.lost?'。接触前曾断报。':'。')+' 有回波 '+validFrames+'/'+trial.frameCount+' 帧。';
  bars();paint();
}
function adjust(change){
  custom=true;
  const c=config({...trial.config,...change});
  rebuild(c,t*trial.config.speed/c.speed);
}
function preset(i){
  custom=false;selected=(i+SCENES.length)%SCENES.length;
  rebuild(config(SCENES[selected][1]));
}
SCENES.forEach(([text],i)=>$('preset').add(opt(i,text)));
const mine=opt('custom','自定义');mine.disabled=true;$('preset').add(mine);
$('prev').onclick=()=>preset(selected-1);
$('next').onclick=()=>preset(selected+1);
$('preset').onchange=e=>preset(+e.target.value);
$('motion').onchange=e=>adjust({motion:e.target.value});
$('sensor').onchange=e=>adjust({sensor:e.target.value});
$('center').onclick=()=>adjust({motion:'fixed',shift:0});
$('lean').onclick=()=>adjust({motion:'fixed',shift:8});
$('cone').onclick=e=>{const b=e.currentTarget;b.setAttribute('aria-pressed',b.getAttribute('aria-pressed')!=='true');paint()};
for(const btn of $('views').children)btn.onclick=()=>{
  for(const b of $('views').children)b.setAttribute('aria-pressed',b===btn);
  viewer.angle(btn.dataset.v);
};
$('play').onclick=play;
$('reset').onclick=()=>seek(0);
$('jump').onclick=()=>{if(trial.hit)seek(trial.hit.time)};
$('seek').oninput=e=>seek(+e.target.value);
$('info').onclick=()=>{pause();$('guide').showModal()};
$('close').onclick=()=>$('guide').close();
document.addEventListener('visibilitychange',()=>{if(document.hidden)pause()});
document.addEventListener('keydown',e=>{
  if(savedScene||$('lab').hidden||$('guide').open||e.ctrlKey||e.metaKey||e.altKey||e.target.matches('input,select,button,summary'))return;
  if(e.code==='Space'){e.preventDefault();play()}
  if(e.code==='ArrowLeft'||e.code==='ArrowRight'){e.preventDefault();seek(t+(e.code==='ArrowLeft'?-1:1)/RATE)}
});

function download(data,name,type){
  const a=document.createElement('a');
  const url=URL.createObjectURL(new Blob([data],{type}));a.href=url;
  a.download='pretouch-'+Date.now()+'-'+name;a.click();setTimeout(()=>URL.revokeObjectURL(url),30000);
}
$('export').onclick=()=>download(JSON.stringify({...trial,cursor:t}),'trial.json','application/json');
$('load').onclick=()=>$('file').click();
$('file').onchange=async e=>{
  const file=e.target.files[0];if(!file)return;
  try{
    if(file.size>48*1024*1024)throw Error('文件过大');
    const data=JSON.parse(await file.text());
    if(!data || typeof data!=='object'||Array.isArray(data))throw Error('无法识别配置');
    if(data.version && data.version!==VERSION)throw Error('回放版本不符');
    const options=data.config??data;
    if(!options||!Object.keys(BASE).some(k=>Object.hasOwn(options,k)))throw Error('缺少场景参数');
    const c=config(options);
    showLab();custom=true;rebuild(c,Number.isFinite(data.cursor)?Math.max(data.cursor,0):null);
  }catch(err){
    $('error').hidden=false;$('error').textContent='读取失败：'+err.message;
    setTimeout(()=>$('error').hidden=true,4200);
  }finally{e.target.value=''}
};
let rows=[],busy=false,page=0;
let savedScene=null,example;
function forkLayout(open){
  $('forkTab').setAttribute('aria-pressed',open);
  $('export').disabled=open;
  $('lab').classList.toggle('fork',open);
  $('forkPanel').hidden=$('forkStrip').hidden=!open;
  $('settings').hidden=open;
}
function leaveFork(){
  if(!savedScene)return;
  ({trial,t}=savedScene);savedScene=null;forkLayout(false);
}
function showLab(){
  leaveFork();
  $('lab').hidden=false;$('batch').hidden=true;$('export').disabled=false;
  $('labTab').setAttribute('aria-pressed',true);$('suiteTab').setAttribute('aria-pressed',false);
  paint();
}
$('forkTab').onclick=()=>{
  pause();showLab();
  example??=forkExample();
  savedScene={trial,t};trial=example.straight;t=example.at;
  forkLayout(true);$('labTab').setAttribute('aria-pressed',false);
  $('forkCaption').textContent='已收到 '+example.count+' 帧深度和头位观测';
  $('choiceTime').textContent=sec(t);
  $('forkAnswer').hidden=true;
  for(const id of ['warnNow','holdOff'])$(id).setAttribute('aria-pressed',false);
  $('forkStrip').querySelector('.sequence').classList.remove('show');
  $('branchTime').innerHTML='<strong>?</strong>下一步动作';
  $('endTime').innerHTML='<strong>?</strong>接触结果';
  paint();
};
function reveal(warn){
  const {straight,drift,at,move}=example;
  $('forkAnswer').hidden=false;
  $('warnNow').setAttribute('aria-pressed',warn);
  $('holdOff').setAttribute('aria-pressed',!warn);
  $('forkStrip').querySelector('.sequence').classList.add('show');
  $('branchTime').innerHTML='<strong>'+sec(move)+'</strong>#330 才开始右移';
  $('endTime').innerHTML='<strong>'+sec(drift.hit.time)+'</strong>仅 #330 接触';
  $('forkVerdict').textContent=warn?'一趟及时，一趟误报':'一趟不用报，一趟将来不及';
  $('forkWhy').textContent='两趟的深度和头位读数到现在都相同。再过 '+sec(move-at)+
    '，#330 才开始向右移头。等你分辨出来，离接触已不足 '+sec(TARGET)+'。';
  $('straight').onclick=()=>replayRow(straight,at,drift);
  $('drift').onclick=()=>replayRow(drift,at,straight);
}
$('warnNow').onclick=()=>reveal(true);
$('holdOff').onclick=()=>reveal(false);
function replayRow(row,cursor,branch){
  showLab();custom=true;rebuild(row.config,cursor);
  const other=branch??rows[(row.id-1)^1]; // Each fixed/late pair occupies two adjacent rows.
  const otherResult=other.results.C;
  const compare=otherResult.lead==null?names[otherResult.outcome]:sec(otherResult.lead);
  $('hint').textContent='批量 #'+row.id+' · '+(row.config.motion==='fixed'?'保持偏移':'临近才偏头')+
    '。切换另一趟，保留当前时刻，对比 C 的首报。';
  $('swap').hidden=false;
  $('swap').textContent='⇄  #'+other.id+'　'+(other.config.motion==='fixed'?'保持偏移':'临近才偏头')+' · C '+compare;
  if(branch){
    const action=r=>r.config.shift===0?'一直居中':'临近右移';
    $('hint').textContent='两种未来 #'+row.id+' · '+action(row)+'。从定格时刻播放，看头位何时开始变化。';
    $('swap').textContent='⇄  #'+other.id+'　'+action(other)+' · C '+compare;
  }
  $('swap').onclick=()=>replayRow(other,t,branch?row:null);
  window.scrollTo(0,0);
}
$('examplePair').onclick=()=>replayRow(rows[88]);
function refreshResults(){
  const subset=$('subset').value,filter=$('filter').value;
  const movement=$('movement').value;
  const part=rows.filter(r=>(subset==='all'||subset===r.config.sensor)&&(movement==='all'||movement===r.config.motion));
  const s=summarize(part);
  $('denoms').textContent=s.total+' 趟 · 接触 '+s.contacts+' · 未接触 '+(s.total-s.contacts)+' · 整趟无回波 '+s.absent;
  $('summary').innerHTML=MODELS.map(k=>{
    const a=s[k];
    return '<tr><td>'+k+'　'+NAMES[k]+'</td><td class="ok">'+a.timely+'</td><td>'+a.late+'</td><td class="bad">'+
      a.miss+'</td><td>'+a.false+'</td><td>'+a.lost+'</td></tr>';
  }).join('');
  const filtered=part.filter(row=>{
    const {B,C}=row.results;
    return {changed:B.outcome!==C.outcome,miss:['miss','late'].includes(C.outcome),
      false:C.outcome==='false',lost:C.lost,all:true}[filter];
  });
  const total=Math.ceil(filtered.length/8);page=Math.max(0,Math.min(page,total-1));
  $('page').textContent=filtered.length+' 趟 · '+(total?page+1:0)+' / '+total;
  $('back').disabled=!page;$('forward').disabled=page+1>=total;
  $('cases').replaceChildren();
  for(const r of filtered.slice(8*page,8*page+8)){
    const c=r.config,tr=document.createElement('tr');
    tr.innerHTML='<td>#'+r.id+'</td><td>'+(c.sensor==='rough'?'扰动':'理想')+'</td><td>'+c.speed+' cm/s</td><td>'+
      c.level+' cm</td><td>'+c.edge+' cm</td><td>'+signed(c.shift)+' cm</td><td>'+(c.motion==='fixed'?'保持':'临近')+'</td><td>'+(r.hit?PARTS[r.hit.part]:'—')+'</td>'+
      MODELS.map(k=>'<td class="'+tone[r.results[k].outcome]+'">'+names[r.results[k].outcome]+'</td>').join('')+
      '<td><button>复现 ↗</button></td>';
    tr.querySelector('button').onclick=()=>replayRow(r);
    $('cases').append(tr);
  }
}
function execute(){
  if(busy)return;
  busy=true;page=0;$('progress').value=0;$('stats').hidden=true;
  $('rerun').disabled=$('csv').disabled=$('examplePair').disabled=true;
  const jobs=Array.from(suite()),pending=[];
  function chunk(){
    const start=performance.now();
    do{pending.push({id:pending.length+1,...run(jobs[pending.length],false)})}
    while(pending.length<jobs.length&&performance.now()-start<24);
    $('progress').value=pending.length;
    $('rerun').textContent='计算中 '+pending.length+'/'+jobs.length;
    if(pending.length<jobs.length){setTimeout(chunk,0);return}
    rows=pending;
    busy=false;$('stats').hidden=false;$('rerun').disabled=$('csv').disabled=$('examplePair').disabled=false;
    $('rerun').textContent='重新运行';refreshResults();
  }
  requestAnimationFrame(chunk);
}
$('labTab').onclick=showLab;
$('suiteTab').onclick=()=>{
  pause();leaveFork();$('lab').hidden=true;$('batch').hidden=false;$('export').disabled=true;
  $('suiteTab').setAttribute('aria-pressed',true);$('labTab').setAttribute('aria-pressed',false);
  if(!rows.length)execute();
};
$('rerun').onclick=execute;
$('back').onclick=()=>{page--;refreshResults()};
$('forward').onclick=()=>{page++;refreshResults()};
for(const id of ['movement','subset','filter'])$(id).onchange=()=>{page=0;refreshResults()};
$('csv').onclick=()=>{
  const fields=['outcome','first','lead','part','requests','lost'];
  const titles=['id',...Object.keys(BASE),'truth','contact_s','valid_frames','frames',...MODELS.flatMap(k=>fields.map(f=>k+'_'+f))];
  const items=rows.map(r=>[r.id,...Object.values(r.config),r.hit?.part,r.hit?.time,r.validFrames,r.frameCount,
    ...MODELS.flatMap(k=>fields.map(f=>r.results[k][f]))].join(','));
  download([titles.join(','),...items].join('\r\n'),'all.csv','text/csv');
};
preset(0);
