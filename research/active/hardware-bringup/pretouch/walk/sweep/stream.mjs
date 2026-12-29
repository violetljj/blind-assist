// One immutable physical recording; the public reader never exposes material,
// paired scene, contact, device motion truth, or oscillator / seed parameters.
import {prepare} from '../engine.mjs';
import {logPath} from '../run.mjs';
import {createOptical,project} from './optical.mjs';
import {motion} from './imu.mjs';

const EPS=1e-8;
const cache=new WeakMap();
export function course(scene){
  if(cache.has(scene))return cache.get(scene);
  const {cfg,objects,poses}=prepare(scene.spec);
  if(!cfg.physics||cfg.mount!=='chest'||cfg.res!==8||cfg.pitch!==6||cfg.fov!==45)
    throw Error('Expected v2 single chest +6° physical 8×8');
  const track=poses.filter(p=>p.s<=400+EPS),judge=logPath(cfg,objects);
  for(const p of track)judge.add(p);
  const hit=judge.events[0]??null,stop=hit?.t??track.at(-1).t;
  if(scene.positive!==undefined&&(!!hit!==scene.positive||hit&&hit.id!=='target'))
    throw Error('Bad geometry: '+scene.id);
  const posesToStop=track.filter(p=>p.t<=stop+EPS).map(Object.freeze);
  const {height,speed,hold,delay,pitch,res,fov,mount}=cfg;
  const calibration=Object.freeze({height,speed,hold,delay,pitch,res,fov,mount});
  const value={cfg,calibration,boxes:objects,poses:posesToStop,hit,stop};
  cache.set(scene,value);
  return value;
}

function mount(c,p){
  return {t:p.t,x:p.x,y:c.height-p.duck-41,s:p.s+16};
}
function truth(c,p,wear){
  const {dx,dy,ds,pitch,roll,yaw}=wear.at(p.t),base=mount(c,p);
  return {t:p.t,x:base.x+dx,y:base.y+dy,s:base.s+ds,pitch,roll,yaw};
}
function samples(c,poses,i,wear,cam){
  if(i===0)return [cam];
  return [5,3,1].map(k=>{
    const t=cam.t-c.exposure/1000*k/6;
    if(t<=0)return truth(c,{...poses[0],t},wear);
    let j=i;
    while(poses[j-1].t>t)j--;
    const a=poses[j-1],b=poses[j],u=(t-a.t)/(b.t-a.t);
    const at=name=>a[name]+u*(b[name]-a[name]);
    return truth(c,{t,x:at('x'),s:at('s'),duck:at('duck')},wear);
  });
}

export function capture(scene,u,dual=false){
  const {cfg,poses,boxes}=course(scene);
  const {seed,ambient,rho,kind,offset,wearSeed}=u;
  const objects=boxes.map(o=>o.id==='target'&&rho!=null?{...o,rho}:o);
  const sensor=createOptical({...cfg,ambient,seed,quality:true,dual},objects);
  const wear=motion(kind,wearSeed,offset);
  const frames=[];
  for(let i=0;i<poses.length;i+=4){
    const p=poses[i];
    if(p.t+cfg.delay/1000>poses.at(-1).t+EPS)break;
    const actual=truth(cfg,p,wear);
    const raw=sensor(actual,i/4,samples(cfg,poses,i,wear,actual));
    frames.push({raw,actual,imu:wear.read(p.t)});
  }
  return {unit:u,frames};
}

function extrinsics(mode,where,measured,initial){
  const {actual,imu}=measured;
  switch(mode){
    case 'fixed': return {...where,pitch:6,roll:0,yaw:0};
    case 'start': return {...where,...initial};
    case 'imu': return {...where,...imu};
    case 'attitude': return {...where,pitch:actual.pitch,roll:actual.roll,yaw:actual.yaw};
    case 'oracle': return actual;
    default: throw Error('Bad projection mode '+mode);
  }
}

// The projection is at exposure close, not at delivery or nominal mid-stride.
// Future poses never enter the online method; the judge stops at first touch.
export function replay(scene,record,mode,quality=false){
  const {poses,calibration,hit,stop,boxes}=course(scene);
  const {frames,unit}=record;
  const ticks=[];
  let i=0;
  for(const p of poses){
    let f=null;
    if(i<frames.length&&frames[i].raw.t+calibration.delay/1000<=p.t+EPS){
      const where=mount(calibration,poses[4*i]);
      if(where.t!==frames[i].raw.t)throw Error('Recording / pose mismatch');
      const lens=extrinsics(mode,where,frames[i],frames[0].imu);
      const {t,views,points}=project(frames[i].raw,lens);
      const v=views[0];
      v.depth=Object.freeze(Array.from(v.depth));
      if(quality)v.signal=Object.freeze(Array.from(frames[i].raw.signal));
      f=Object.freeze({t,views:Object.freeze([Object.freeze(v)]),
        points:Object.freeze(points.map(Object.freeze))});
      i++;
    }
    ticks.push({p,f});
  }
  if(i!==frames.length)throw Error('Extra frames after contact');
  return {scene,unit:{...unit,mode},ticks,calibration,boxes,hit,stop};
}
