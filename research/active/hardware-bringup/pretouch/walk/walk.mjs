import {PARTS,body} from '../model.mjs';
import {defaults,limits,sizes,reference} from './run.mjs';
import {prepare,THRESHOLD} from './engine.mjs';
import {courses,generate} from './course.mjs';
import {createPlayer} from './player.mjs';
import {createWorld} from './world.mjs';
import {createReadout} from './readout.mjs';
import {setupPhotons} from './photons.mjs';

const $=id=>document.getElementById(id);
const pressed=(id,v)=>$(id).setAttribute('aria-pressed',v);
const flag=id=>$(id).getAttribute('aria-pressed')==='true';
const sec=t=>t.toFixed(3)+' s';
const cm=v=>Math.round(v)+' cm';
const option=(text,value)=>new Option(text,String(value));
const match=(el,attr,value)=>{
  for(const button of $(el).children)button.setAttribute('aria-pressed',button.dataset[attr]===value);
};
let errorTimer;
function error(e){
  $('error').textContent=e.message;$('error').hidden=false;
  clearTimeout(errorTimer);errorTimer=setTimeout(()=>$('error').hidden=true,6200);
}

// Exact X/Y or S/Y sections are available even on a machine without WebGL.
function flatWorld(){
  const old=$('world'),canvas=old.cloneNode();
  old.replaceWith(canvas);
  const ctx=canvas.getContext('2d');
  $('flat').hidden=false;$('cone').hidden=true;
  for(const b of $('angles').children)b.hidden=!['front','side'].includes(b.dataset.mode);
  match('angles','mode','side');
  let side=true,c,objects;
  return {angle(next){side=next==='side'},setScene(cfg,list){c=cfg;objects=list},
    paint(p,{hit,cloud,points}){
      const w=canvas.width=2*canvas.clientWidth,h=canvas.height=2*canvas.clientHeight;
      const f=Math.min(w/(side?520:320),h/225);
      const sx=x=>w/2+f*(x-(side?p.s+88:0)),sy=y=>h*.52+f*(126-y);
      ctx.fillStyle='#142831';ctx.fillRect(0,0,w,h);
      for(const {id,r,p:q} of body(c.height-p.duck,p.lean)){
        ctx.beginPath();ctx.ellipse(sx(side?p.s:q[0]+p.x),sy(q[1]),f*r[side?2:0],f*r[1],0,0,Math.PI*2);
        ctx.fillStyle=!cloud&&hit?.part===id?'#ff9176':'#d2e5e5';ctx.fill();
        ctx.strokeStyle='#375565';ctx.stroke();
      }
      if(cloud){
        ctx.fillStyle='#67eac7';
        for(const [x,y,s] of points)ctx.fillRect(sx(side?s:x)-3,sy(y)-3,6,6);
      }else for(const o of objects){
        if(!side&&(o.s+o.d/2<p.s-12||o.s-o.d/2>p.s+325))continue;
        const width=side?o.d:o.w;
        ctx.fillStyle='#ffad56bc';
        ctx.fillRect(sx((side?o.s:o.x)-width/2),sy(o.y+o.h/2),f*width,f*o.h);
      }
    }};
}
let world;
try{world=createWorld($('world'))}
catch(e){console.warn('WebGL unavailable:',e);world=flatWorld()}
const photons=setupPhotons($('lab'));
const output=createReadout({
  inspect:()=>show('lab'),
  apply:(cfg,time)=>{
    update({cfg:{...player.cfg,...cfg},cursor:Math.round(time*60)});
    show('walk');pane('read');
  }
});
let player,source='0',label='交替避让',script='demo',undo=null;
let tab='walk',page='read',playing=false,driving=false,raf,last,carry=0;
const keys=new Set();

function show(next){
  pause();tab=next;
  for(const id of ['walk','table','lab'])$(id).hidden=id!==tab;
  match('nav','tab',next);
  const {cfg,objects,poses,current:{pose,frame}}=player;
  if(tab==='table')output.table(cfg,objects,poses,player.report());
  else if(tab==='lab'){
    // A user may jump straight from settings to the optical bench.
    output.paint(cfg,frame);
    const {eye,zone}=output.selection();
    photons(cfg,objects,pose,frame,eye,zone);
  }else paint();
}
function pane(next){
  page=next;
  for(const id of ['read','hardware','design'])$(id).hidden=id!==page;
  match('panes','page',next);
  if(page!=='read')pause();
  paint();
}
for(const b of $('nav').children)b.onclick=()=>show(b.dataset.tab);
for(const b of $('panes').children)b.onclick=()=>pane(b.dataset.page);
for(const b of $('angles').children)b.onclick=()=>{
  match('angles','mode',b.dataset.mode);world.angle(b.dataset.mode);paint();
};
for(const id of ['cone','cloud'])$(id).onclick=()=>{pressed(id,!flag(id));paint()};

function title(hit){
  return sec(hit.t)+' · '+(player.objects.find(o=>o.id===hit.id)?.name??hit.id)+' · '+PARTS[hit.part];
}
function events(){
  const hits=player.events,empty=!hits.length,full=player.poses.at(-1).s>=player.cfg.length;
  $('events').replaceChildren(...(empty?[option('当前轨迹无接触',-1)]:hits.map((e,i)=>option(title(e),i))));
  for(const id of ['events','impact','before','locate'])$(id).disabled=empty;
  $('verdict').classList.toggle('hit',!empty);
  $('verdict').textContent=(full?'整趟':'已录片段')+(empty?'未接触':'共 '+hits.length+' 次接触。首次：'+title(hits[0]));
}
function paint(){
  if(tab!=='walk')return;
  const state=player.current;
  const {pose:p,index,feedback:f,contacts,rig,frame}=state;
  const hit=contacts.find(e=>e===player.events[+$('events').value])??state.hit;
  world.paint(p,{rig,points:f.points,hit,selected:page==='design'?$('object').value:null,
    cloud:flag('cloud'),cone:flag('cone')});
  $('mode').textContent=(driving?'手动接管':script==='demo'?'示范轨迹':script==='return'?'回正轨迹':script==='straight'?'直行轨迹':'记录回放')+' · '+(index+1)+' 帧';
  $('mileage').textContent=(p.s/100).toFixed(2)+' m';$('clock').textContent=sec(p.t);
  $('caption').textContent=driving?'A / D  侧移　 Q / E  偏头　 S  下蹲　 空格  暂停':
    '身躯 '+cm(p.x)+'　 偏头 '+cm(p.lean)+'　 下蹲 '+cm(p.duck);
  $('notice').hidden=!hit;
  if(hit)$('notice').textContent=title(hit);
  for(const id of ['left','right']){
    $(id).style.width=(100*f[id])+'%';$(id).classList.toggle('hot',f[id]>=THRESHOLD);
  }
  const risk=Math.max(f.left,f.right);
  $('part').textContent=risk?(PARTS[f.part]??'上身')+' · '+risk.toFixed(2):'左右反馈';
  if(page==='read')output.paint(player.cfg,frame);
  output.strip(state);
  $('seek').max=player.poses.length-1;$('seek').value=index;
  $('pathInfo').textContent='上左 / 下右　·　红线接触　·　'+player.events.length+' 次';
  $('pathInfo').nextElementSibling.textContent=(player.poses.at(-1).s/100).toFixed(2)+' m';
  $('prev').disabled=!index;$('next').disabled=index>=player.poses.length-1;
  pressed('drive',driving);$('drive').textContent=driving?'退出接管':'接管假人';
  $('restore').disabled=!undo;
}

function pause(){
  cancelAnimationFrame(raf);playing=false;$('play').textContent='播放';keys.clear();
}
function seek(index){pause();driving=false;player.seek(index);paint()}
function jump(event,lead=0){
  if(!event)return;
  $('events').value=player.events.indexOf(event);
  const target=Math.max(0,event.t-lead);
  seek(player.poses.findIndex(p=>p.t+1e-8>=target));
}
function tick(now){
  if(!playing)return;
  carry+=Math.min(.2,Math.max(0,(now-last)/1000))*Number($('rate').value)*60;
  last=now;
  let dirty=false;
  while(carry>=1){
    carry--;dirty=true;
    const target=driving?{
      x:keys.has('KeyD')?80:keys.has('KeyA')?-80:player.current.pose.x,
      lean:keys.has('KeyE')?13:keys.has('KeyQ')?-13:0,
      duck:keys.has('KeyS')?40:0
    }:null;
    const state=player.advance(target);
    if(state.hit){
      if(driving)events();
      $('events').value=player.events.indexOf(state.hit);
    }
    const done=driving?state.pose.s>=player.cfg.length:state.index===player.poses.length-1;
    if(done||state.hit&&$('pauseAt').checked){
      if(done&&driving){driving=false;events()}
      pause();break;
    }
  }
  if(dirty)paint();
  if(playing)raf=requestAnimationFrame(tick);
}
function toggle(){
  if(playing){pause();return}
  if(!driving&&player.index===player.poses.length-1)player.seek(0);
  playing=true;carry=0;last=performance.now();
  $('play').textContent='暂停';raf=requestAnimationFrame(tick);
}
function remember(){
  undo={...structuredClone(player.run),label,source,script,cursor:player.index,id:$('object').value};
}
function drive(){
  pause();
  if(driving){driving=false;events();paint();return}
  remember();
  if(player.current.pose.s>=player.cfg.length)player.seek(0);
  player.branch();driving=true;script='live';
  for(const id of ['demo','return','straight'])pressed(id,false);
  events();paint();toggle();
}
$('play').onclick=toggle;
$('restart').onclick=()=>seek(0);
$('drive').onclick=drive;
$('prev').onclick=()=>seek(player.index-1);
$('next').onclick=()=>seek(player.index+1);
$('seek').oninput=e=>seek(+e.target.value);
$('strip').onclick=e=>{
  const rect=e.currentTarget.getBoundingClientRect();
  seek((e.clientX-rect.left)/rect.width*(player.poses.length-1));
};
$('impact').onclick=()=>jump(player.hit);
$('events').onchange=$('locate').onclick=()=>jump(player.events[+$('events').value]);
$('before').onclick=()=>jump(player.events[+$('events').value],1);
$('restore').onclick=()=>{
  if(!undo)return;
  const data=undo;undo=null;load(data);
};
window.addEventListener('blur',pause);
document.addEventListener('visibilitychange',()=>{if(document.hidden)pause()});
document.addEventListener('keyup',e=>keys.delete(e.code));
document.addEventListener('keydown',e=>{
  if(tab!=='walk'||$('guide').open||e.altKey||e.ctrlKey||e.metaKey)return;
  if(e.target.matches('input,select,textarea'))return;
  if(e.code==='Space'){e.preventDefault();if(!e.repeat)toggle();return}
  if(e.code==='ArrowLeft'||e.code==='ArrowRight'){
    e.preventDefault();seek(player.index+(e.shiftKey?60:1)*(e.code==='ArrowLeft'?-1:1));
  }
  if(driving&&['KeyA','KeyD','KeyS','KeyQ','KeyE'].includes(e.code)){
    keys.add(e.code);e.preventDefault();
  }
});
$('help').onclick=()=>{pause();$('guide').showModal()};
$('close').onclick=()=>$('guide').close();

const controls=new Map();
function setting(section,key,name,unit,shape=false){
  const [lo,hi,step=1]=(shape?sizes:limits)[key];
  const node=document.createElement('label'),id=(shape?'o-':'c-')+key;
  node.innerHTML='<span>'+name+'</span>'+(key==='seed'?'':'<input aria-label="'+name+'" type="range" id="'+id+'-slide">')+
    '<input aria-label="'+name+' 数值" id="'+id+'" type="number"><em>'+unit+'</em>';
  $(section).append(node);
  const value=$(id),slide=$(id+'-slide');
  const inputs=Array.from(node.querySelectorAll('input'));
  const sync=v=>{for(const e of inputs)e.value=v};
  for(const e of inputs){
    e.min=lo;e.max=hi;e.step=step;
    e.oninput=()=>{if(e===slide)value.value=e.value};
    e.onchange=()=>{
      const v=e.valueAsNumber;
      if(!Number.isFinite(v)||!e.validity.valid){
        sync(shape?selected()[key]:player.cfg[key]);return;
      }
      sync(v);
      if(shape)edit({[key]:v});
      else configure({[key]:v});
    };
  }
  controls.set(key,{node,sync,shape});
}
for(const [key,name,unit] of [
  ['pitch','仰角','°'],['fov','水平视场','°'],['delay','处理延迟','ms'],['hold','点记忆','ms'],
  ['exposure','曝光','ms'],['power','发射功率','%'],['ambient','背景计数',''],['seed','随机种子','']
])setting('rigSettings',key,name,unit);
for(const [key,name,unit] of [
  ['x','横向位置','cm'],['y','中心高度','cm'],['s','纵向位置','cm'],['w','宽度','cm'],
  ['h','厚度','cm'],['d','纵深','cm'],['rho','近红外反射率','']
])setting('shape',key,name,unit,true);
setting('person','height','身高','cm');setting('person','speed','行进速度','cm/s');

const selected=()=>player.objects.find(o=>o.id===$('object').value);
function syncObjects(id){
  const items=player.objects;
  $('object').replaceChildren(...(items.length?items.map(o=>option(o.name,o.id)):[option('空场景','')]));
  if(items.some(o=>o.id===id))$('object').value=id;
  $('object').disabled=$('remove').disabled=$('shape').hidden=!items.length;
  $('add').disabled=items.length>=20;
  if(items.length)for(const [key,c] of controls)if(c.shape)c.sync(selected()[key]);
}
function load(data){
  pause();
  const next=createPlayer(data.cfg,data.objects,data.poses);
  player=next;driving=false;
  source=data.source??'custom';script=data.script??'record';label=data.label??'自定义';
  player.seek(data.cursor??(player.hit?Math.ceil(player.hit.t*60):Math.round(80*60/player.cfg.speed)));
  const {cfg,objects}=player;
  world.setScene(cfg,objects);
  $('custom').text=label;
  $('preset').value=source;
  $('description').textContent=courses[source]?.description??label;
  $('model').value=cfg.physics?'tof':cfg.res;
  $('mount').value=cfg.mount;$('noise').checked=cfg.noise;
  $('noiseLabel').textContent=cfg.physics?'光子涨落':'失读与扰动';
  for(const [key,c] of controls)if(!c.shape){
    c.sync(cfg[key]);c.node.hidden=!cfg.physics&&['power','ambient','exposure'].includes(key);
  }
  syncObjects(data.id);
  for(const k of ['straight','demo','return'])pressed(k,script===k);
  events();paint();
}
function update(changes){
  remember();
  load({...player.run,source,script,label,id:$('object').value,cursor:player.index,...changes});
}
function configure(patch){
  const cfg={...player.cfg,...patch};
  if(cfg.speed!==player.cfg.speed){
    const next=['demo','return'].includes(script)?script:'straight';
    update({cfg,script:next,poses:reference(cfg,next==='return'?'return':next==='demo'),
      cursor:Math.round(player.current.pose.s*60/cfg.speed)});
  }else update({cfg});
}
function objectsChanged(objects,id){
  update({objects,id,source:'custom',label:'自定义 · '+objects.length+' 件'});
}
function edit(patch){
  const obj=selected();
  objectsChanged(player.objects.map(o=>o===obj?{...o,...patch}:o),obj.id);
}
$('object').onchange=e=>{syncObjects(e.target.value);paint()};
$('add').onclick=()=>{
  let n=1;
  while(player.objects.some(o=>o.id==='o'+n))n++;
  const id='o'+n;
  const s=Math.max(120,Math.min(1100,Math.round(player.current.pose.s)+160));
  objectsChanged([...player.objects,{id,name:'横杆 '+n,x:56,y:161,s,w:120,h:10,d:14,rho:.5}],id);
};
$('remove').onclick=()=>objectsChanged(player.objects.filter(o=>o!==selected()));
let down;
$('world').addEventListener('pointerdown',e=>{down=[e.clientX,e.clientY]});
$('world').addEventListener('pointerup',e=>{
  if(!down||Math.hypot(e.clientX-down[0],e.clientY-down[1])>4)return;
  const id=world.pick?.(e.clientX,e.clientY);
  if(id){syncObjects(id);pane('design')}
});
$('mount').onchange=e=>configure({mount:e.target.value});
$('model').onchange=e=>{
  const physics=e.target.value==='tof';
  configure({physics,res:physics?8:+e.target.value});
};
$('noise').onchange=e=>configure({noise:e.target.checked});

courses.forEach((c,i)=>$('preset').add(option(c.name,i)));
const custom=option('自定义','custom');custom.id='custom';custom.disabled=true;$('preset').add(custom);
function route(i){
  if(player)remember();
  const cfg=player?.cfg??defaults;
  const mode=i===0?'demo':i===1?'return':'straight';
  const random=i===-1,seed=Math.floor(Math.random()*2147483647);
  load({cfg,objects:random?generate(seed):courses[i].objects,
    poses:reference(cfg,mode==='return'?'return':mode==='demo'),
    source:random?'custom':String(i),label:random?'随机 #'+seed:'自定义',
    script:mode,cursor:Math.round(80*60/cfg.speed)});
}
$('preset').onchange=e=>route(+e.target.value);
$('shuffle').onclick=()=>route(-1);
for(const k of ['straight','demo','return'])$(k).onclick=()=>{
  update({script:k,poses:reference(player.cfg,k==='return'?'return':k==='demo')});
};
$('save').onclick=()=>{
  pause();
  const data=JSON.stringify({...player.run,cursor:player.index});
  const url=URL.createObjectURL(new Blob([data],{type:'application/json'}));
  const link=document.createElement('a');link.href=url;link.download='pretouch-walk-'+Date.now()+'.json';
  link.click();setTimeout(()=>URL.revokeObjectURL(url),30000);
};
async function read(file){
  if(!file)return;
  pause();
  try{
    if(file.size>48*1024*1024)throw Error('轨迹文件超过 48 MB');
    const data=JSON.parse((await file.text()).replace(/^\uFEFF/,''));
    const input=data?.run??data;
    if(!input||!['version','scene','motion','cfg','sceneSeed','rho','edit'].some(k=>Object.hasOwn(input,k)))
      throw Error('缺少引擎轨迹或场景参数');
    const run=prepare(input);
    const cursor=Number.isInteger(input.cursor)?input.cursor:null;
    remember();load({...run,cursor,label:'载入 · '+file.name.slice(0,25)});
    show('walk');pane('read');
  }catch(e){error(e)}
}
$('load').onclick=()=>{pause();$('file').click()};
$('file').onchange=e=>{read(e.target.files[0]);e.target.value=''};
window.addEventListener('dragover',e=>e.preventDefault());
window.addEventListener('drop',e=>{e.preventDefault();read(e.dataTransfer.files[0])});
route(0);
