// Only the evaluator sees scene metadata. Keep the online paths separate
// from post-hoc scoring, and account for 66 ms + 60 Hz delivery rounding.
import assert from 'node:assert/strict';
import {worldPolicies} from '../sweep/blind-body.mjs';
import {score} from '../occupancy/harness.mjs';
import {assignWire} from '../filament/wires.mjs';
import {playback,trim} from '../filament/judge.mjs';
import {validate} from '../filament/shoot.mjs';
import {region,layouts} from '../filament/transport.mjs';
import {readout,layers} from './chain.mjs';

const cut=region(layouts.trim),EPS=1e-8;
function nearTarget(q,boxes){
  if(boxes[0]?.segment)return assignWire(q,boxes)==='target';
  let any=false;
  for(const b of boxes){
    const x=Math.max(0,Math.abs(q[0]-b.x)-b.w/2);
    const y=Math.max(0,Math.abs(q[1]-b.y)-b.h/2);
    const s=Math.max(0,Math.abs(q[2]-b.s)-b.d/2);
    if(x*x+y*y+s*s>36)continue;
    if(b.id!=='target')return false;
    any=true;
  }
  return any;
}

function feed(record,obs,profile,plugins,modify){
  const update=readout(profile,plugins);
  const points=Object.fromEntries(['trim',...Object.keys(plugins)].map(k=>[k,null]));
  let i=0;
  const ticks=obs.ticks.map(({p,f})=>{
    if(!f)return {p,f};
    const {raw}=record.frames[i++];
    assert.equal(f.t,raw.t);
    const packet={counts:cut(raw.band),ambient:raw.ambient};
    const {counts,ambient}=modify?modify(packet,i):packet;
    const hits=update(p,f,counts,ambient),all=f.points.slice();
    const [x,y,s]=obs.origins.get(f.t);
    for(const [k,list] of Object.entries(hits)){
      for(const {source:q} of list){
        all.push(q);
        if(obs.hit&&points[k]===null&&nearTarget([q[0]+x,q[1]+y,q[2]+s],obs.boxes))
          points[k]=p.t;
      }
    }
    return {p,f:{t:f.t,main:f,hits,points:all}};
  });
  return {ticks,points};
}

function short(r){
  const {first,firstId,related,part,seconds,bursts,held,outcome,lead}=r;
  return {first,firstId,related,part,seconds,bursts,held,outcome,lead};
}
export const label=(head,name)=>head==='centre'?name:head+'~'+name;
export function evaluate(entry,i,{opt,model},channels,heads={centre:null},modify=null,trace){
  const scene=entry.scenes[i],record=entry.records[i];
  const obs=playback(scene,record,opt,{delay:66}),profile=validate(opt);
  const plugins=Object.fromEntries(Object.entries(channels).map(([k,c])=>[k,c.make(profile)]));
  const {ticks,points}=feed(record,obs,profile,plugins,modify);
  const policies={},strict={},finished=new Set();
  for(const [key,head] of Object.entries(heads)){
    if(head)assert.equal(head.length,ticks.length);
    let branch;
    for(const name of ['trim',...Object.keys(channels)]){
      const tag=label(key,name);
      policies[tag]=cfg=>{
        branch??=layers(cfg,model);
        const decide=branch(name,channels[name]);
        let j=0;
        return (p,f)=>decide(p,f,head?head[j++]:0);
      };
    }
  }
  const recordFirst=(tag,step)=>{
    if(trace)trace(tag,step);
    if(finished.has(tag))return;
    if(step.risk>=.45&&step.id==='target')strict[tag]??=step.t;
    else if(step.risk>=.45||strict[tag]!==undefined){
      if(strict[tag]===undefined||step.t-strict[tag]<.20-EPS)strict[tag]=null;
      finished.add(tag);
    }
  };
  const alarm=score({...obs,ticks},worldPolicies(obs,policies),recordFirst,
    scene.group==='wire'?assignWire:undefined);
  const alarms={},onset={};
  for(const r of alarm){
    alarms[r.name]=short(r);
    const t=strict[r.name];
    onset[r.name]=r.outcome==='timely'&&r.first===t&&t!==null&&
      (finished.has(r.name)||obs.stop-t>=.20-EPS);
  }
  return {...trim(entry),positive:scene.positive,hit:obs.hit?.part??null,stop:obs.stop,
    views:{run:{point:obs.point,echo:obs.echo,alarms}},points,onset};
}
