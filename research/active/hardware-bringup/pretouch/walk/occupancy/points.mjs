// Control: NO cell extent, neighbouring pixels or estimation. Only change
// the time and transverse gates, rather than comparing against a weak cutoff.
import {body,RATE} from '../../model.mjs';

export const controls=[];
// The same diagonal sweep for each candidate; choose one on old data.
for(const duration of [0,200,850])for(const padding of [0,2,4])
  for(const advance of [0.9,1.15,1.4])controls.push({duration,padding,advance});

export function points(cfg,{duration,padding,advance}){
  const memory=[],horizon=cfg.speed*advance;
  let last=-Infinity;
  return (pose,frame)=>{
    if(frame&&frame.t>last&&frame.t<=pose.t+1e-8){
      memory.push(frame);last=frame.t;
    }
    const start=Math.max(last,pose.t-cfg.delay/1000-1/RATE)-duration/1000;
    while(memory.length&&memory[0].t<start-1e-8)memory.shift();
    let best=0,part=null,source=null,captured=null,left=0,right=0;
    const forms=body(cfg.height-pose.duck,pose.lean);
    for(const f of memory)for(const p of f.points){
      const x=p[0]-pose.x,s=p[2]-pose.s;
      if(s>horizon+14||s< -13||Math.abs(x)>26+padding)continue;
      for(const a of forms){
        const dx=x-a.p[0],dy=p[1]-a.p[1];
        if(Math.abs(dx)>a.r[0]+padding||Math.abs(dy)>a.r[1]+padding)continue;
        const q=(dx/(a.r[0]+padding))**2+(dy/(a.r[1]+padding))**2;
        if(q>1)continue;
        const half=a.r[2]*Math.sqrt(1-q);
        if(s< -half||s-half>horizon)continue;
        const pressure=1-.54*Math.max(0,s-half)/horizon;
        if(x<=0)left=Math.max(left,pressure);
        if(x>=0)right=Math.max(right,pressure);
        if(pressure<=best)continue;
        best=pressure;part=a.id;source=p;captured=f.t;
      }
    }
    return {left,right,part,source,captured};
  };
}
