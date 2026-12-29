// Compare single strongest vs nearer / farther valid vs both. A secondary
// return can be valid while the winning peak is outside the depth gate.
import {project} from './optical.mjs';
import {assisted} from './assist.mjs';

function merge(f,raw,rule,quality){
  if(!raw.secondary)throw Error('Multi-return recording required');
  if(!raw.secondary.some(Boolean))return f;
  const v=f.views[0];
  const copy=a=>Object.freeze(Array.from(a));
  const view={...v};
  let points;
  if(rule==='both'){
    view.secondary=copy(raw.secondary);
    if(quality)view.secondarySignal=copy(raw.secondarySignal);
    const extra=project({t:f.t,depth:view.secondary},v).points;
    points=f.points.concat(extra.map(Object.freeze));
  }else{
    const depth=v.depth.slice(),power=quality?v.signal.slice():null;
    for(let k=0;k<64;k++){
      const a=depth[k],b=raw.secondary[k];
      if(!b||a&&(rule==='near'?a<=b:a>=b))continue;
      depth[k]=b;
      if(power)power[k]=raw.secondarySignal[k];
    }
    view.depth=Object.freeze(depth);
    if(power)view.signal=Object.freeze(power);
    points=project({t:f.t,depth},v).points.map(Object.freeze);
  }
  return Object.freeze({t:f.t,views:Object.freeze([Object.freeze(view)]),points:Object.freeze(points)});
}

export function replay(scene,record,mode,quality=false){
  const [attitude,rule,...rest]=mode.split(':');
  const out=assisted(scene,record,attitude,quality);
  if(!rule)return out;
  if(rest.length||!['near','far','both'].includes(rule))throw Error('Bad rule '+mode);
  let i=0;
  for(const tick of out.ticks)if(tick.f)
    tick.f=merge(tick.f,record.frames[i++].raw,rule,quality);
  out.unit.mode=mode;
  return out;
}
