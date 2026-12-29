// Output-side perturbations, NOT another optical simulation. All use
// measurements at or before frame close, never later gait/IMU samples.
import {slotLag} from './acquisition.mjs';
import {basis} from './optical.mjs';

function gains(values,seed,span){
  return Object.freeze(values.map((v,k)=>{
    // Same channel gain for all frames of this trial and its matched pair.
    let x=Math.imul((seed^(k+1)*0x6a09e667),0x7feb352d);
    x=Math.imul(x^(x>>>15),0x846ca68b);
    const g=1+span*(2*((x^(x>>>16))>>>0)/4294967296-1);
    return Math.min(2048,Math.round(v*g/16)*16);
  }));
}

const keys=['x','y','s','roll','pitch','yaw'];
function atTime(a,b,lag,dt){
  const u=Math.min(1,lag/dt),c={};
  for(const k of keys)c[k]=b[k]+u*(a[k]-b[k]);
  return Object.freeze(c);
}
export function deskew(frame,previous,profile,method,view){
  const {slots,exposure}=profile;
  const n=slots&&method==='sync'?4:1;
  const origins=Array.from({length:n},(_,k)=>{
    const delta=slots?slotLag(n===4?k:1.5,exposure):0;
    return atTime(previous.views[0],view,delta+exposure/2000,frame.t-previous.t);
  });
  view.centres=Object.freeze(Array.from(view.depth,(_,k)=>origins[n===1?0:slots[k]]));
  const axes=origins.map(basis);
  const points=[],step=Math.tan(view.fov*Math.PI/360)/4;
  for(const depths of [view.depth,view.secondary])if(depths){
    for(let k=0;k<64;k++){
      const d=depths[k];
      if(!d)continue;
      const j=n===1?0:slots[k],o=origins[j],[r,h,s]=axes[j];
      const u=(k%8-3.5)*step,v=(3.5-(k>>3))*step;
      points.push(Object.freeze([
        o.x+d*(u*r[0]+v*h[0]+s[0]),o.y+d*(u*r[1]+v*h[1]+s[1]),
        o.s+d*(u*r[2]+v*h[2]+s[2])
      ]));
    }
  }
  return Object.freeze(points);
}

export function condition(obs,record,modifiers){
  if(!modifiers.length)return obs;
  const sync=modifiers.filter(m=>m==='sync'||m==='mid');
  const error=modifiers.filter(m=>m==='gain'||m==='harsh');
  if(sync.length>1||error.length>1||sync.length+error.length!==modifiers.length)
    throw Error('Invalid modifiers');
  const profile=record.profile??{exposure:15};
  let previous;
  for(const tick of obs.ticks){
    const f=tick.f;
    if(!f)continue;
    const view={...f.views[0]};
    if(error.length&&view.signal){
      const span=error[0]==='gain' ? .25 : .5;
      view.signal=gains(view.signal,record.unit.wearSeed,span);
      if(view.secondarySignal)
        view.secondarySignal=gains(view.secondarySignal,record.unit.wearSeed,span);
    }
    const points=sync.length&&previous?deskew(f,previous,profile,sync[0],view):f.points;
    tick.f=Object.freeze({t:f.t,views:Object.freeze([Object.freeze(view)]),points});
    previous=f;
  }
  return obs;
}
