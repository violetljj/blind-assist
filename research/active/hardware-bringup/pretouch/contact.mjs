// Independent reference: continuous ellipsoid vs AABB, never samples a depth image.
import {body,block,knots,railZ} from './model.mjs';

const clip=(v,l,h)=>Math.min(h,Math.max(l,v));

// Split when the closest feature changes. Within each interval the squared
// distance to the box in radius-normalized coordinates is a quadratic.
export function sweep(p,q,r,{lo,hi}) {
  const d=q.map((v,i)=>v-p[i]);
  const cuts=[0,1];
  for(let i=0;i<3;i++) if(d[i]!==0) for(const b of [lo[i],hi[i]]) {
    const u=(b-p[i])/d[i];
    if(u>0 && u<1) cuts.push(u);
  }
  cuts.sort((a,b)=>a-b);
  for(let j=1;j<cuts.length;j++){
    const l=cuts[j-1],h=cuts[j],m=(l+h)/2;
    if(l===h) continue;
    let a=0,b=0,c=-1;
    for(let i=0;i<3;i++){
      const v=p[i]+m*d[i];
      if(v>=lo[i] && v<=hi[i]) continue;
      const z=(p[i]+l*d[i]-clip(v,lo[i],hi[i]))/r[i], w=d[i]/r[i];
      a+=w*w; b+=z*w; c+=z*z;
    }
    let u=l;
    if(c>1e-10) {
      const disc=b*b-a*c;
      if(!a || b>=0 || disc < -1e-10) continue;
      u+=c/(-b+Math.sqrt(Math.max(0,disc)));
      if(u>h+1e-10) continue;
    }
    u=clip(u,l,h);
    return {fraction:u,point:p.map((v,i)=>clip(v+d[i]*u,lo[i],hi[i]))};
  }
  return null;
}

export function contacts(c) {
  const path=knots(c),box=block(c),hits=new Map();
  for(let j=1;j<path.length;j++){
    const [t0,x0]=path[j-1], [t1,x1]=path[j];
    const start=body(c.height,x0),end=body(c.height,x1);
    start.forEach(({id,p,r},i)=>{
      if(hits.has(id))return;
      const q=end[i].p;
      p[2]+=railZ(c,t0); q[2]+=railZ(c,t1);
      const hit=sweep(p,q,r,box);
      if(hit) hits.set(id,{part:id,time:t0+(t1-t0)*hit.fraction,point:hit.point});
    });
  }
  return [...hits.values()].sort((a,b)=>a.time-b.time);
}
