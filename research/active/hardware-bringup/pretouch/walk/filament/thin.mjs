// Optional, additive edge alert. Only the calibrated primary depth grid and
// the corresponding measured supports are consumed. Distances in cm, time in s.
import {body} from '../../model.mjs';

const EPS=1e-8;
const HISTORY=.5, NEW=.4, HOLD=1/15;
const BAND=9, NEAR=180;
const crossing=(a,b)=>Math.abs(a.s-b.s)<=BAND;
const sameRow=(a,b)=>Math.abs(a.y-b.y)<=Math.max(8,.9*Math.max(a.w,b.w));

function primary(frame,p){
  const v=frame.views[0];
  if(frame.views.length!==1||v.depth.length!==64)throw Error('Expected one 8x8 depth view');
  const step=2*Math.tan(v.fov*Math.PI/360)/8;
  const list=[];
  for(let k=0;k<64;k++)if(v.depth[k]>0){
    const source=frame.points[list.length];
    const [x,y,s]=source;
    list.push({x,y,s,w:v.depth[k]*step,d:s-p.s,source});
  }
  return {t:frame.t,list};
}

function eligible(a,history,x,needSupport){
  const t=history.at(-1).t;
  let support=false;
  for(const frame of history){
    const age=t-frame.t;
    for(const b of frame.list){
      if(a===b)continue;
      const dx=Math.abs(a.x-b.x),dy=Math.abs(a.y-b.y),dz=a.s-b.s;
      // Do not treat a gap between arms or a newly uncovered return at the
      // edge of an occluder as evidence of a continuous thin surface.
      if(dz>12&&dz<120&&dx<=42&&dy<=24)return false;
      if(!crossing(a,b))continue;
      if(!sameRow(a,b)){
        if(dx<=38&&dy<=48)return false;
        continue;
      }
      if((a.x-x)*(b.x-x)<0)return false;
      if(dx>40)continue;
      if(age>NEW+EPS||b.d>NEAR)return false;
      if(age<=.2+EPS&&Math.abs(b.x-x)<Math.abs(a.x-x)-.4*b.w)return false;
      // A separate spatial neighbour or an independent nearby exposure,
      // never another clock tick using this same measurement.
      if(dx<=1.5*Math.max(a.w,b.w)&&(age>EPS||dx>.5*a.w))support=true;
    }
  }
  return !needSupport||support;
}

export function thin(cfg,{variant='guarded'}={}){
  if(!['bare','single','guarded'].includes(variant))throw Error('Invalid edge variant');
  const head=body(cfg.height,0).find(v=>v.id==='head');
  const delay=cfg.delay/1000;
  const history=[];
  let held=null,last=-Infinity;
  return (p,f,answer)=>{
    const x=p.x+p.lean,y=head.p[1]-p.duck;
    if(f&&f.t>last+EPS&&f.t<=p.t-delay+EPS&&p.t-delay-f.t<=HOLD+EPS){
      last=f.t;
      while(history.length&&last-history[0].t>HISTORY+EPS)history.shift();
      const current=primary(f,p);
      history.push(current);
      let best=null,excess=Infinity;
      for(const a of current.list){
        const dx=Math.abs(a.x-x)-head.r[0],dy=Math.abs(a.y-y);
        if(dx<0||dx>.5*a.w||dy>head.r[1]*2/3||a.d>NEAR)continue;
        const ttl=(a.d-8)/(p.rate??cfg.speed);
        if(ttl<.70||ttl>1.20||dx>=excess)continue;
        if(variant!=='bare'&&!eligible(a,history,x,variant==='guarded'))continue;
        best=a;excess=dx;
      }
      held=best?{t:p.t,x,y,request:{
        left:best.x<=p.x ? .5 : 0,right:best.x>=p.x ? .5 : 0,
        part:'head',captured:f.t,source:best.source
      }}:null;
    }
    if(held&&(p.t-held.t>=HOLD-EPS||x!==held.x||y!==held.y))held=null;
    if(!held||Math.max(answer.left,answer.right)>=.45)return answer;
    return held.request;
  };
}
