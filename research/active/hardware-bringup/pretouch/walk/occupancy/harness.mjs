// A single physical stream shared by the online strategies. Do not share the
// simulation run or cfg (scene, seed, material, calibration error) with them.
import {createHash} from 'node:crypto';
import {prepare,THRESHOLD,LEAD} from '../engine.mjs';
import {logPath} from '../run.mjs';
import {createPipeline} from '../bench.mjs';

const EPS=1e-8;
const paths=new WeakMap();
function path(scene){
  if(paths.has(scene))return paths.get(scene);
  const run=prepare(scene.spec),poses=run.poses.filter(p=>p.s<=400+EPS);
  const judge=logPath(run.cfg,run.objects);
  for(const p of poses)judge.add(p);
  const hit=judge.events[0]??null;
  if(!!hit!==scene.positive||hit&&hit.id!=='target')throw Error('Wrong contact '+scene.id);
  const stop=hit?.t??poses.at(-1).t;
  const value={cfg:run.cfg,objects:run.objects,hit,stop,
    poses:poses.filter(p=>p.t<=stop+EPS).map(Object.freeze)};
  paths.set(scene,value);
  return value;
}

// For tilt-error controls, render from the ACTUAL pose but reconstruct
// measured points with nominal extrinsics. Range and zone identity stay put.
export function packet(frame,pitch){
  if(!frame)return null;
  const {zones,depth,...v}=frame.views[0];
  const rad=(pitch-v.pitch)*Math.PI/180,c=Math.cos(rad),s=Math.sin(rad);
  const points=frame.points.map(([x,y,z])=>Object.freeze(rad===0?[x,y,z]:[
    x,v.y+c*(y-v.y)+s*(z-v.s),v.s+c*(z-v.s)-s*(y-v.y)
  ]));
  const view=Object.freeze({...v,pitch,depth:Object.freeze(Array.from(depth))});
  return Object.freeze({t:frame.t,views:Object.freeze([view]),points:Object.freeze(points)});
}

export function observe(scene,unit){
  const {cfg,objects,poses,hit,stop}=path(scene);
  const {rho,ambient,seed,error}=unit;
  const boxes=objects.map(o=>o.id==='target'?{...o,rho}:o);
  const {height,speed,hold,delay,pitch,res,fov,mount}=cfg;
  const calibration=Object.freeze({height,speed,hold,delay,pitch,res,fov,mount});
  const sample=createPipeline({...cfg,ambient,seed,pitch:pitch+error},boxes,false);
  const ticks=poses.map(p=>({p,f:packet(sample(p).frame,pitch)}));
  return {unit,scene,calibration,boxes,hit,stop,ticks};
}

// Post-processing diagnostic, never passed to predictors. Are the two
// recorded inputs identical up to the last acceptable alert in the hit trial?
export function prefix(obs,positive){
  const deadline=path(positive).stop-LEAD;
  const hash=createHash('sha256').update(JSON.stringify(obs.calibration));
  for(const {p,f} of obs.ticks){
    if(p.t>deadline+EPS)break;
    hash.update(JSON.stringify([p,f]));
  }
  return hash.digest('hex');
}

function assign(q,boxes){
  if(!q)return null;
  let id=null;
  for(const o of boxes){
    const dx=Math.max(0,Math.abs(q[0]-o.x)-o.w/2);
    const dy=Math.max(0,Math.abs(q[1]-o.y)-o.h/2);
    const dz=Math.max(0,Math.abs(q[2]-o.s)-o.d/2);
    if(dx*dx+dy*dy+dz*dz>36)continue;
    if(id!==null)return null;
    id=o.id;
  }
  return id;
}

// Attribution and timestamps are private to the judge, never fed back.
export function score(obs,policies,trace,attribute=assign){
  const {unit,scene,boxes,hit,stop,calibration,ticks}=obs;
  const judges=Object.entries(policies).map(([name,start])=>({
    name,receive:start(calibration),first:null,firstId:null,related:null,part:null,
    peak:0,earlyPeak:0,seconds:0,bursts:0,held:0,from:null
  }));
  const delivered=new Set(),supported=new Set();
  let valid=0;
  for(let i=0;i<ticks.length;i++){
    const {p,f}=ticks[i],end=ticks[i+1]?.p.t??stop;
    if(f){delivered.add(f.t);if(f.points.length){valid++;supported.add(f.t)}}
    for(const j of judges){
      const v=j.receive(p,f),risk=Math.max(v.left,v.right);
      if(!(risk>=0&&risk<=1))throw Error(j.name+' invalid risk');
      const active=risk>=THRESHOLD;
      if(active&&(!v.source||v.source.length!==3||!v.source.every(Number.isFinite)
         ||!supported.has(v.captured)))throw Error(j.name+' invalid support at '+p.t);
      const id=attribute(v.source,boxes),matched=hit&&id===hit.id;
      j.peak=Math.max(j.peak,risk);
      if(matched&&p.t<=stop-LEAD+EPS)j.earlyPeak=Math.max(j.earlyPeak,risk);
      if(active){
        if(!j.on)j.bursts++;
        if(j.first===null){j.first=p.t;j.firstId=id}
        j.seconds+=end-p.t;
      }
      j.on=active;
      if(active&&matched){
        if(j.related===null){j.related=p.t;j.part=v.part??null}
        j.from??=p.t;
        if(j.from<=stop-LEAD+EPS)j.held=Math.max(j.held,end-j.from);
      }else j.from=null;
      if(trace)trace(j.name,{t:p.t,packet:f?.t??null,risk,id,
        source:v.source,captured:v.captured,part:v.part});
    }
  }
  return judges.map(j=>{
    const {name,first,firstId,related,part,peak,earlyPeak,seconds,bursts,held}=j;
    const lead=related===null?null:Math.max(0,stop-related);
    const outcome=hit?(lead===null?(first===null?'silent':'unmatched'):
      lead+EPS<LEAD?'late':'timely'):first===null?'quiet':'alert';
    return {...unit,group:scene.group??'dev',family:scene.family,positive:scene.positive,
      hit:hit?.part??null,stop,frames:delivered.size,valid,name,first,firstId,related,
      part,peak,earlyPeak,seconds,bursts,held,lead,outcome};
  });
}
