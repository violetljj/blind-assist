// Causal lateral estimate from one or two anonymous spot detections.
// The live receiver never sees the route, random seeds or true clip positions.
import {fixture as f,frame,turn} from '../filament/marker-camera.mjs';
import {bridge} from '../filament/bridge.mjs';
import {earBus} from './auricle-rig.mjs';

const EPS=1e-8,life=13/60,plane=f.headY-5,front=3;
const med=a=>a.sort((x,y)=>x-y)[a.length>>1];
const clip=x=>Math.min(13,Math.max(-13,x));

function ground({spots,orientation}){
  if(!Array.isArray(spots)||!orientation||
    !['pitch','roll','yaw'].every(k=>Number.isFinite(orientation[k])))
    throw Error('Invalid spot packet');
  const {axes,c}=frame(orientation),out=[];
  for(const uv of spots){
    if(!Array.isArray(uv)||uv.length!==2||!uv.every(Number.isFinite)||
      uv[0]<0||uv[0]>=f.w||uv[1]<0||uv[1]>=f.h)throw Error('Invalid pixel');
    const [u,v]=uv,[x,y,z]=turn(axes,[(u-f.w/2)/f.f,(f.h/2-v)/f.f,1]);
    if(y<=.35)return [];
    const scale=(plane-c[1])/y;
    out.push({x:c[0]+x*scale,z:c[2]+z*scale});
  }
  return out.sort((a,b)=>a.x-b.x);
}

function pair([a,b,...extra]){
  if(!a||!b||extra.length)return null;
  const dx=b.x-a.x,dz=b.z-a.z,span=Math.hypot(dx,dz);
  if(span<13||span>30||dx/span<.55||Math.abs((a.z+b.z)/2-front*dx/span)>6)return null;
  const centre=(a.x+b.x)/2+front*dz/span;
  if(Math.abs(centre)>16)return null;
  return {centre,ends:[a,b]};
}

function calibrate(zero){
  const rows=zero.map(x=>pair(ground(x))).filter(v=>v&&Math.abs(v.centre)<4.5);
  if(rows.length<3)return null;
  const ends=[0,1].map(i=>({x:med(rows.map(v=>v.ends[i].x)),z:med(rows.map(v=>v.ends[i].z))}));
  return {ends,centre:med(rows.map(v=>v.centre)),half:(ends[1].x-ends[0].x)/2};
}

// Under yaw alone each endpoint travels on a horizontal circle. The first
// two terms of B - sqrt(B² - 2F*dz - dz²) give a bounded local correction.
// The measured dz also contains pitch, roll and noise, so shrink the term.
function singleton(p,anchor,prior,dt){
  if(!anchor)return null;
  const values=[];
  for(const [i,a] of anchor.ends.entries()){
    const dz=p.z-a.z;
    if(Math.abs(dz)>9)continue;
    const cm=p.x-a.x+(i?1:-1)*.75*(front+.5*dz)*dz/anchor.half;
    // When history expires require a unique side over the whole plausible
    // lateral range. Nearest-to-centre can invert left and right at large lean.
    if(Math.abs(cm)>15||prior!==null&&Math.abs(cm-prior)>Math.min(9,2.5+55*dt))continue;
    values.push(cm);
  }
  return values.length===1&&(prior!==null||Math.abs(values[0])<=8)?values[0]:null;
}

export function earReceiver(zero,{single=true}={}){
  const anchor=calibrate(zero),fade=bridge('fade');
  let last=null,previous=-Infinity,latest=-Infinity;
  function tick(now,packet=null){
    if(!Number.isFinite(now)||now<0||now<=previous)throw Error('Nonmonotone tick');
    if(packet){
      const {t,arrival}=packet;
      if(!Number.isFinite(t)||!Number.isFinite(arrival)||t<=latest||t<0||arrival<t||
        arrival>now+EPS)throw Error('Invalid ear packet clock');
      const pts=ground(packet);
      const both=pair(pts);
      const dt=last?t-last.t:Infinity,prior=last&&dt<=.3+EPS?last.cm:null;
      const cm=both?both.centre-(anchor?.centre??0):
        single&&pts.length===1?singleton(pts[0],anchor,prior,dt):null;
      if(cm!==null&&now-t<=life+EPS)last={cm:clip(cm),t};
      latest=t;
    }
    previous=now;
    const age=last?Math.max(0,now-last.t):null;
    const ok=age!==null&&age<=life+EPS;
    const result=fade(now,{age,ok,cm:ok?last.cm:0});
    return {cm:result.cm===0?0:result.cm,ok};
  }
  return {tick,calibrated:!!anchor};
}

export function replayEar({zero,packets},n,options={}){
  const {tick}=earReceiver(zero,options);
  const cm=[],ok=[];
  let next=0;
  for(let j=0;j<n;j++){
    const now=j/60,p=packets[next];
    const row=tick(now,p&&p.arrival<=now+EPS?packets[next++]:null);
    cm.push(row.cm);ok.push(row.ok);
  }
  return {cm,ok};
}

export function auricle(poses,seed,options){
  return replayEar(earBus(poses,seed,options),poses.length,options);
}
