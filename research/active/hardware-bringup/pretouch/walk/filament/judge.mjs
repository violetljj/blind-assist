// Offline judge. Only the measured stream and an optional measured head
// channel cross into headReader. No metadata is included in these packets.
import {course} from '../sweep/stream.mjs';
import {worldPolicies} from '../sweep/blind-body.mjs';
import {score} from '../occupancy/harness.mjs';
import {reader,chooseDepth,headReader,baseline} from './flow.mjs';

const EPS=1e-8;
function matches(q,boxes){
  let found=false;
  for(const b of boxes){
    const dx=Math.max(0,Math.abs(q[0]-b.x)-b.w/2);
    const dy=Math.max(0,Math.abs(q[1]-b.y)-b.h/2);
    const dz=Math.max(0,Math.abs(q[2]-b.s)-b.d/2);
    if(dx*dx+dy*dy+dz*dz>36)continue;
    if(b.id!=='target')return false;
    found=true;
  }
  return found;
}
export function packet(frame,channel,signal){
  const v=chooseDepth(frame.raw,channel);
  return {t:v.t,...frame.measured,depth:v.depth,...(signal?{signal:v.signal}:{})};
}

export function playback(scene,record,opt,{channel='main',delay=33,signal=false}={}){
  const {cfg,poses,hit,stop,boxes}=course(scene);
  const {tick,cfg:calibration}=reader(cfg.height,opt,delay,signal);
  const head=calibration.mount==='forehead';
  const ticks=[],origins=new Map();
  let i=0,point=null,echo=null,any=null;
  const first=record.times[channel==='near'?'dual':channel];
  for(const truth of poses){
    const now=truth.t;
    const raw=record.frames[i],deliver=raw&&raw.raw.t+delay/1000<=now+EPS;
    const {p,f,health}=tick(now,deliver?packet(record.frames[i++],channel,signal):null);
    if(health==='gap')throw Error('Clock gap '+now);
    ticks.push({p,f});
    origins.set(now,[truth.x+(head?truth.lean:0),-truth.duck,truth.s-p.s]);
    if(!f)continue;
    if(f.t===first)echo=now;
    if(f.points.length&&any===null)any=now;
    if(hit&&point===null){
      const [x,y,s]=origins.get(f.t);
      if(f.points.some(q=>matches([q[0]+x,q[1]+y,q[2]+s],boxes)))point=now;
    }
  }
  return {scene,unit:{},ticks,calibration,origins,boxes,hit,stop,point,echo,any};
}
function compact(r){
  return {first:r.first,firstId:r.firstId,related:r.related,part:r.part,
    seconds:r.seconds,bursts:r.bursts,held:r.held,outcome:r.outcome,lead:r.lead};
}

export function assess(obs,model,groups,trace){
  const rules={};
  for(const {methods,key,cm} of groups){
    let read;
    for(const name of methods){
      const label=key?key+(name==='D'?'':'~'+name):name;
      if(Object.hasOwn(rules,label))throw Error('Duplicate policy '+label);
      rules[label]=cfg=>{
        if(name==='p1'||name==='R')return baseline(cfg,name);
        read??=headReader(cfg,model,methods.filter(m=>m!=='R'&&m!=='p1'));
        let i=0;
        return (p,f)=>read(name,cm?cm[i++]:0,p,f);
      };
    }
  }
  return Object.fromEntries(score(obs,worldPolicies(obs,rules),trace).map(r=>[r.name,compact(r)]));
}

export function trim(x){
  const {id,group,family,spec}=x.scenes[0];
  const {seed,kind,ambient,gait}=x.unit;
  const box=spec.scene[0];
  return {id,group,family,seed,kind,ambient,gait,speed:spec.cfg.speed,
    rho:box?.rho,h:box?.h};
}
