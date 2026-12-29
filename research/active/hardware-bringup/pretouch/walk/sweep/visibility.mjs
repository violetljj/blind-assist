// Offline only. Oracle coordinates, scene boxes and paired labels never enter a policy.
import {join} from 'node:path';
import {LEAD} from '../engine.mjs';
import {basis} from './optical.mjs';
import {inertialTrack} from './imu.mjs';
import {mountInputs} from './acquisition.mjs';
import {course} from './stream.mjs';
import {open,read} from './pool.mjs';

const EPS=1e-8,TAN=Math.tan(Math.PI/8),TOL=6;
const levels=['noRay','occluded','visibleNoReturn','secondaryOnly','primary'];
const axial=Float64Array.from({length:64},(_,z)=>
  1/Math.hypot(1,((z%8+.5)/4-1)*TAN,(1-((z>>3)+.5)/4)*TAN));
const grids=new Map();
function grid(sub=4){
  if(![4,8,12,16,24,32,48].includes(sub))throw Error('Invalid visibility sub-grid');
  if(!grids.has(sub)){
    const size=8*sub;
    const zone=Uint8Array.from({length:size},(_,i)=>Math.floor(i/sub));
    const slope=Float64Array.from(zone,(z,i)=>((z+(i%sub+.5)/sub)/4-1)*TAN);
    const cos=Float64Array.from({length:size*size},(_,i)=>
      1/Math.hypot(1,slope[i%size],slope[Math.floor(i/size)]));
    grids.set(sub,{size,zone,slope,cos});
  }
  return grids.get(sub);
}

function camera(cfg,p,wear,profile){
  const {dx,dy,ds,pitch,roll,yaw}=wear.at(p.t);
  const head=profile.head;
  return {t:p.t,x:p.x+(head?p.lean:0)+dx,y:cfg.height-p.duck-(head?10:41)+dy,
    s:p.s+16+ds,pitch,roll,yaw};
}

// Match capture's midpoint quadrature using the body track and the continuous
// physical mount trajectory, not interpolated IMU values or frame-end angles.
export function exposure({cfg,poses},wear,index,profile={}){
  const i=index*4,p=poses[i];
  const span=profile.exposure??cfg.exposure;
  if(!Number.isFinite(span)||span<=0)throw Error('Invalid visibility exposure');
  function atTime(t){
    if(t<=0)return {...camera(cfg,poses[0],wear,profile),t};
    let j=i;
    while(poses[j-1].t>t)j--;
    const a=poses[j-1],b=poses[j],u=(t-a.t)/(b.t-a.t);
    const at=name=>a[name]+u*(b[name]-a[name]);
    return camera(cfg,{t,x:at('x'),s:at('s'),duck:at('duck'),lean:at('lean')},wear,profile);
  }
  if(profile.slots==null){
    if(!i)return [camera(cfg,p,wear,profile)];
    return [5,3,1].map(k=>atTime(p.t-span/1000*k/6));
  }
  const samples=[];
  for(let slot=0;slot<4;slot++){
    const end=p.t-(3-slot)*(span+1)/1000;
    for(const k of [5,3,1])samples.push({...atTime(end-span*k/6000),slot});
  }
  return samples;
}

function slab(c,dx,dy,ds,b){
  let lo=0,hi=400;
  if(Math.abs(ds)<1e-12){if(c.s<b.s0||c.s>b.s1)return Infinity}
  else{
    const a=(b.s0-c.s)/ds,h=(b.s1-c.s)/ds;
    lo=Math.max(lo,Math.min(a,h));hi=Math.min(hi,Math.max(a,h));
    if(lo>hi)return Infinity;
  }
  if(Math.abs(dy)<1e-12){if(c.y<b.y0||c.y>b.y1)return Infinity}
  else{
    const a=(b.y0-c.y)/dy,h=(b.y1-c.y)/dy;
    lo=Math.max(lo,Math.min(a,h));hi=Math.min(hi,Math.max(a,h));
    if(lo>hi)return Infinity;
  }
  if(Math.abs(dx)<1e-12){if(c.x<b.x0||c.x>b.x1)return Infinity}
  else{
    const a=(b.x0-c.x)/dx,h=(b.x1-c.x)/dx;
    lo=Math.max(lo,Math.min(a,h));hi=Math.min(hi,Math.max(a,h));
  }
  return lo<=hi?lo:Infinity;
}

// The perspective projections of all eight corners bound a convex target
// entirely ahead of the lens. Otherwise conservatively visit the whole grid.
function bounds(b,c,R,U,F,size){
  let l=size,r=-1,t=size,d=-1;
  for(let i=0;i<8;i++){
    const x=(i&1?b.x0:b.x1)-c.x,y=(i&2?b.y0:b.y1)-c.y,s=(i&4?b.s0:b.s1)-c.s;
    const f=F[0]*x+F[1]*y+F[2]*s;
    if(f<=EPS)return [0,size-1,0,size-1];
    const k=(size/2)/(f*TAN),u=(size-1)/2+k*(R[0]*x+R[1]*y+R[2]*s);
    const v=(size-1)/2-k*(U[0]*x+U[1]*y+U[2]*s);
    l=Math.min(l,u);r=Math.max(r,u);t=Math.min(t,v);d=Math.max(d,v);
  }
  return [Math.max(0,Math.ceil(l-EPS)),Math.min(size-1,Math.floor(r+EPS)),
    Math.max(0,Math.ceil(t-EPS)),Math.min(size-1,Math.floor(d+EPS))];
}

// Return the highest level reached by any sampled ray. Raw depths use the
// zone centre's axial factor even though illumination uses sub-ray slants.
export function tracer(objects,profile={}){
  const {size,zone,slope,cos}=grid(profile.sub);
  const {slots}=profile;
  if(slots!=null&&(!Array.isArray(slots)||slots.length!==64||
    !Array.from(slots).every(s=>Number.isInteger(s)&&s>=0&&s<4)))
    throw Error('Invalid visibility slots');
  const boxes=objects.map(({x,y,s,w,h,d})=>({
    x0:x-w/2,x1:x+w/2,y0:y-h/2,y1:y+h/2,s0:s-d/2,s1:s+d/2
  }));
  const target=objects.findIndex(o=>o.id==='target');
  if(target<0)throw Error('Missing target');
  return (raw,samples)=>{
    let rank=0;
    for(const c of samples){
      const [R,U,F]=basis(c),box=boxes[target];
      if(slots&&c.slot==null)throw Error('Missing exposure slot');
      const [l,r,t,d]=bounds(box,c,R,U,F,size);
      for(let j=t;j<=d;j++)for(let i=l;i<=r;i++){
        const z=8*zone[j]+zone[i];
        if(slots&&slots[z]!==c.slot)continue;
        const u=slope[i],v=-slope[j],a=cos[size*j+i];
        const dx=(R[0]*u+U[0]*v+F[0])*a;
        const dy=(R[1]*u+U[1]*v+F[1])*a;
        const ds=(R[2]*u+U[2]*v+F[2])*a;
        const dist=slab(c,dx,dy,ds,box);
        if(dist<25||dist>400)continue;
        rank=Math.max(rank,1);
        let blocked=false;
        for(let k=0;k<boxes.length;k++)if(k!==target){
          const hit=slab(c,dx,dy,ds,boxes[k]);
          // First object wins an exact tie, even if blind or non-reflecting.
          if(hit<dist||hit===dist&&k<target){blocked=true;break}
        }
        if(blocked)continue;
        rank=Math.max(rank,2);
        if(Math.abs(raw.depth[z]/axial[z]-dist)<=TOL)return 'primary';
        if(raw.secondary&&Math.abs(raw.secondary[z]/axial[z]-dist)<=TOL)rank=3;
      }
    }
    return levels[rank];
  };
}

const cameraKeys=['t','x','y','s','pitch','roll','yaw'];
function equal(a,b){
  if(a?.length!==64||b?.length!==64)throw Error('Incomplete 8×8 packet');
  for(let i=0;i<64;i++)if(a[i]!==b[i])return false;
  return true;
}

export function diagnose(yes,no,dual,track=course(yes.scene),profile={},lead=LEAD){
  if(!Number.isFinite(lead)||lead<0)throw Error('Invalid diagnostic deadline');
  const {cfg,poses,boxes,hit}=track;
  const delay=profile.delay??cfg.delay;
  if(!Number.isFinite(delay)||delay<0)throw Error('Invalid visibility delay');
  const {unit:u,frames:a}=yes.record,{unit:v,frames:b}=no.record;
  if(!hit||hit.id!=='target'||!yes.scene.positive||no.scene.positive!==false||
     yes.scene.family!==no.scene.family||v.id!==u.id+1||
     ['kind','offset','seed','wearSeed','rho','ambient'].some(k=>u[k]!==v[k])||
     ['cfg','motion'].some(k=>JSON.stringify(yes.scene.spec[k])!==JSON.stringify(no.scene.spec[k])))
    throw Error('Unmatched pair '+u.id);

  // Last eligible *delivery tick*, not the exposure that ends at the deadline.
  let last=-Infinity;
  for(const p of poses){
    if(p.t>hit.t-lead+EPS)break;
    last=p.t;
  }
  const trace=tracer(boxes,profile),wear=inertialTrack(...mountInputs(u,profile));
  let n=0,rank=0,sameDepth=true,sameSignal=true,sameExtra=true,sameExtraSignal=true;
  while(poses[n*4]&&poses[n*4].t+delay/1000<=last+EPS){
    const p=poses[n*4],c=camera(cfg,p,wear,profile);
    const x=a[n]?.raw,y=b[n]?.raw;
    if(x?.t!==p.t||y?.t!==p.t||!!x.secondary!==dual||!!y.secondary!==dual||
       cameraKeys.some(k=>a[n].actual[k]!==c[k]||b[n].actual[k]!==c[k])||
       ['pitch','roll','yaw'].some(k=>a[n].imu[k]!==b[n].imu[k]))
      throw Error('Unexpected paired frame '+u.id+':'+n);
    if(!equal(x.depth,y.depth))sameDepth=false;
    if(!equal(x.signal,y.signal))sameSignal=false;
    if(dual){
      if(!equal(x.secondary,y.secondary))sameExtra=false;
      if(!equal(x.secondarySignal,y.secondarySignal))sameExtraSignal=false;
    }
    // One primary match saturates the geometry diagnostic, not the comparison:
    // equality always requires the *entire* positive-deadline prefix.
    if(rank<4)rank=Math.max(rank,levels.indexOf(trace(x,exposure(track,wear,n,profile))));
    n++;
  }
  if([a,b].some(f=>f[n]&&f[n].raw.t+delay/1000<=last+EPS))
    throw Error('Extra early packet '+u.id);
  return {family:yes.scene.family,kind:u.kind,frames:n,level:levels[rank],sameDepth,
    sameDepthSignal:sameDepth&&sameSignal,sameDualDepth:dual?sameDepth&&sameExtra:null,
    sameAll:sameDepth&&sameSignal&&sameExtra&&sameExtraSignal};
}

function counts(){
  return Object.fromEntries(levels.map(k=>[k,0]));
}
function add(map,key,fields,d){
  if(!map.has(key))map.set(key,{...fields,n:0,frames:0,emptyPrefix:0,...counts(),
    sameDepth:0,sameDepthSignal:0,sameDualDepth:d.sameDualDepth===null?null:0,sameAll:0,
    sameDepthByLevel:counts()});
  const out=map.get(key);
  out.n++;
  out.frames+=d.frames;
  if(!d.frames)out.emptyPrefix++;
  out[d.level]++;
  if(d.sameDepth)out.sameDepthByLevel[d.level]++;
  for(const k of ['sameDepth','sameDepthSignal','sameDualDepth','sameAll'])if(d[k])out[k]++;
}

export function visibility(root,stage='lab',ms){
  if(!/^[a-zA-Z0-9][a-zA-Z0-9_-]*$/.test(stage))throw Error('Expected a record stage');
  const dir=join(root,'records',stage);
  const {manifest,run}=open(dir),{meta}=manifest,dual=!!meta.dual;
  let profile=meta.profile??{};
  if(ms!==undefined){
    const delay=Number(ms);
    if(!Number.isInteger(delay)||delay<(meta.profile?0:100)||delay>500)
      throw Error('Invalid or unrecorded delay');
    profile={...profile,delay};
  }
  if(meta.stage!==stage||run.count!==manifest.count)throw Error('Inconsistent record plan');
  const all=new Map(),kinds=new Map(),families=new Map(),rows=new Map();
  let pending=null,previous=null,track;
  for(let i=0;i<run.count;i++)for(const item of read(dir,i)){
    if(!pending){pending=item;continue}
    // Repeated light/noise/motion conditions share the geometric body path.
    const spec=JSON.stringify(pending.scene.spec);
    if(spec!==previous){track=course(pending.scene);previous=spec}
    const d=diagnose(pending,item,dual,track,profile),{family,kind}=d;
    add(all,'total',{},d);
    add(kinds,kind,{kind},d);
    add(families,family,{family},d);
    add(rows,JSON.stringify([family,kind]),{family,kind},d);
    pending=null;
  }
  const total=all.get('total');
  if(pending||!total||total.n*2!==meta.trials)throw Error('Incomplete pairs');
  return {stage,digest:run.digest,dual,...(meta.profile||ms!==undefined?{profile}:{}),
    lead:LEAD,toleranceCm:TOL,total,
    byKind:[...kinds.values()],byFamily:[...families.values()],rows:[...rows.values()]};
}
if(import.meta.main)console.log(JSON.stringify(visibility(...process.argv.slice(2)),null,1));
