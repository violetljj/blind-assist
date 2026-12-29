// Low-cost head-offset experiment for one chest-mounted 8x8 ToF + IMU
// with a SEPARATE upward-looking monochrome centroid camera.
import {fixture as f,frame,turn,images} from './marker-camera.mjs';

const EPS=1e-8,hold=13/60;
const clamp=x=>Math.min(13,Math.max(-13,x));
function validPixel(v){
  return Array.isArray(v)&&v.length===2&&v.every(Number.isFinite)&&
    v[0]>=0&&v[0]<f.w&&v[1]>=0&&v[1]<f.h;
}

// A pair gives a direction as well as a midpoint. A pure look to the
// right would move the frame's midpoint by markerZ*sin(yaw).
export function locate({orientation,spots},useYaw=true){
  if(!Array.isArray(spots)||!spots.every(validPixel)||!orientation||
    !['pitch','roll','yaw'].every(k=>Number.isFinite(orientation[k])))
    throw Error('Invalid camera measurements');
  if(spots.length!==2)return null;
  const {axes,c}=frame(orientation);
  const points=[];
  for(const [u,v] of spots){
    const [dx,dy,dz]=turn(axes,[(u-f.w/2)/f.f,(f.h/2-v)/f.f,1]);
    if(dy<=.35)return null;
    const scale=(f.headY-c[1])/dy;
    points.push([c[0]+dx*scale,c[2]+dz*scale]);
  }
  const [a,b]=points.sort((x,y)=>x[0]-y[0]);
  const x=b[0]-a[0],z=b[1]-a[1],span=Math.hypot(x,z);
  if(span<10||span>21||x/span<.5)return null;
  const centre=(a[0]+b[0])/2;
  const yawSin=-z/span,front=(a[1]+b[1])/2-f.markerZ*x/span;
  if(Math.abs(front)>4.5)return null;
  const cm=centre-f.markerZ*yawSin;
  if(Math.abs(cm)>16)return null;
  return useYaw?cm:centre;
}

// Startup uses only centroids acquired before walking. If there are
// too few inliers, leave the residual installation bias uncorrected.
function origin(zero,useYaw){
  const values=zero.map(r=>locate(r,useYaw)).filter(x=>x!==null&&Math.abs(x)<4.5)
    .sort((a,b)=>a-b);
  if(values.length<3)return null;
  return (values[values.length>>1]+values[(values.length-1)>>1])/2;
}

// Streaming receiver. Never sees a pose, seed, marker identity, future
// measurement or route length. age is seconds since exposure close.
export function markerReceiver(zero=[],{useYaw=true,calibrate=true}={}){
  const anchor=calibrate?origin(zero,useYaw):null;
  let prev=-Infinity,input=-Infinity,last=null;
  function tick(now,packet=null){
    if(!Number.isFinite(now)||now<0||now<=prev)throw Error('Out-of-order camera clock');
    if(packet){
      const {t,arrival}=packet;
      if(!Number.isFinite(t)||!Number.isFinite(arrival)||t<0||t<=input||
        arrival<t||arrival>now+EPS)throw Error('Early or repeated camera packet');
      const x=locate(packet,useYaw);
      input=t;
      if(x!==null&&now-t<=hold+EPS)last={t,cm:clamp(x-(anchor??0))};
    }
    prev=now;
    const age=last?Math.max(0,now-last.t):null;
    const ok=age!==null&&age<=hold+EPS;
    return {cm:ok?last.cm:0,ok,age};
  }
  return {anchor,tick};
}

export function replayMarkers({zero,packets},count,options={}){
  const {tick}=markerReceiver(zero,options),out=[];
  let cursor=0;
  for(let i=0;i<count;i++){
    const t=i/60,packet=packets[cursor];
    if(packet&&packet.arrival<=t+EPS){
      out.push(tick(t,packet));
      cursor++;
    }else out.push(tick(t));
  }
  return out;
}

export function marker(poses,seed,profile='normal'){
  return replayMarkers(images(poses,seed,profile),poses.length);
}
