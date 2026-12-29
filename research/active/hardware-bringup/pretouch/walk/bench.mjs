// Statistics refer to the whole prefix through FIRST contact. In a multi-object
// scene an early alert may refer to a different object; it is not a matched hit.
import {collide} from './course.mjs';
import {createSensor,createFeedback,rig} from './sense.mjs';
import {createToF} from './tof.mjs';

export const THRESHOLD=0.45; // display/aggregation threshold, not a safety criterion
const EPS=1e-8;

// A physical frame is stamped at the end of its exposure. Integrate three
// equal subintervals at their midpoints, interpolating only poses already seen.
// At startup the rig was stationary at pose zero before the clock started.
function exposurePoses(history,span){
  const end=history.at(-1);
  function at(t){
    if(t<=history[0].t)return history[0];
    const i=history.findIndex(p=>p.t>=t);
    const a=history[i-1],b=history[i],u=(t-a.t)/(b.t-a.t);
    const lerp=k=>a[k]+u*(b[k]-a[k]);
    return {t,s:lerp('s'),x:lerp('x'),lean:lerp('lean'),duck:lerp('duck')};
  }
  const same=p=>p.s===end.s&&p.x===end.x&&p.lean===end.lean&&p.duck===end.duck;
  if(history.every(same))return [end];
  return [5,3,1].map(k=>at(end.t-span*k/6));
}

// Call once per recorded 60 Hz pose starting at t=0. If the user rewinds,
// rebuild from the prefix so neither queued frames nor memory leak backwards.
export function createPipeline(cfg,objects,draw=true){
  const sense=cfg.physics ? createToF(cfg,objects,rig) : createSensor(cfg,objects);
  const update=createFeedback(cfg,draw);
  const pending=[],lag=cfg.delay/1000;
  const history=[],span=(cfg.exposure??15)/1000;
  let tick=0;
  return pose=>{
    if(cfg.physics){
      history.push(pose);
      while(history.length>1 && history[1].t<=pose.t-span)history.shift();
    }
    if(tick%4===0){
      const samples=cfg.physics?exposurePoses(history,span):undefined;
      pending.push(sense(pose,tick/4,samples));
    }
    tick++;
    // Even a zero delay delivers the freshly sampled frame on this same step.
    const frame=pending.length && pending[0].t+lag<=pose.t+EPS ? pending.shift() : null;
    return {frame,feedback:update(pose,frame)};
  };
}

function firstContact(cfg,objects,poses){
  for(let i=0;i<poses.length;i++){
    const [hit]=collide(cfg,objects,poses[Math.max(0,i-1)],poses[i]);
    if(hit)return hit;
  }
  return null;
}

function measure(cfg,objects,poses,hit,stop){
  const receive=createPipeline(cfg,objects,false);
  let first=null,frames=0,valid=0,requests=0,seconds=0,on=false;
  for(let i=0;i<poses.length;i++){
    const pose=poses[i];
    if(pose.t>stop+EPS)break;
    const {frame,feedback}=receive(pose);
    if(frame){
      frames++;
      if(frame.points.length)valid++; // either shoulder suffices; one tick = one frame
    }
    const active=Math.max(feedback.left,feedback.right)>=THRESHOLD;
    if(active&&!on){
      requests++;
      first??=Math.min(pose.t,stop);
    }
    // Zero-order hold: no credit for a full tick beyond the contact or last pose.
    if(active)seconds+=Math.max(0,Math.min(stop,poses[i+1]?.t??stop)-pose.t);
    on=active;
  }
  return {first,lead:hit&&first!==null ? stop-first : null,
    frames,valid,ratio:frames ? valid/frames : null,seconds,requests,
    miss:hit!==null&&first===null};
}

export function compare(cfg,objects,poses){
  if(!poses.length)throw Error('需要至少一帧姿态');
  const duration=poses.at(-1).t,hit=firstContact(cfg,objects,poses),stop=hit?.t??duration;
  const profiles=[
    ['当前方案',cfg.mount,cfg.res,!!cfg.physics,cfg.noise],
    ['胸前 8×8 物理','chest',8,true,cfg.noise],
    ['头部 8×8 物理','head',8,true,cfg.noise],
    ['双肩 8×8 物理','dual',8,true,cfg.noise],
    ['胸前 8×8 几何','chest',8,false,false],
    ['胸前 24×16 几何','chest',24,false,false]
  ];
  const cache=new Map();
  const rows=profiles.map(([label,mount,res,physics,noise])=>{
    const key=[mount,res,physics,noise].join(':');
    if(!cache.has(key))
      cache.set(key,measure({...cfg,mount,res,physics,noise},objects,poses,hit,stop));
    return {label,mount,res,physics,noise,...cache.get(key)};
  });
  return {duration,stop,hit,threshold:THRESHOLD,rows};
}
