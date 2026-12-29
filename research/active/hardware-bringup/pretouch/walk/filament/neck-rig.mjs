// Two timestamped six-axis sensors. Simulation only. Coordinates: x right,
// y up, s forward (cm). No scenario/geometry data enter neckReader().
import {sampleIMU,inertialTrack} from '../sweep/imu.mjs';
import {basis} from '../sweep/optical.mjs';
import {bodySpecific} from '../sweep/body-imu.mjs';

export const hardware=Object.freeze({
  // Additional transport time after the original 8 ms IMU latency.
  ideal:  {angle:0,arm:0,delay:0,hz:60},
  normal: {angle:3,arm:1,delay:.025,hz:30},
  stress: {angle:8,arm:2,delay:.100,hz:10}
});
export const HZ=100,G=980.665,DT=1/HZ;
export const arm=Object.freeze([0,3.5,10]); // centre to forehead, not the neck lever
const dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
function world(m,v){
  const [r,u,f]=m,[x,y,s]=v;
  return [r[0]*x+u[0]*y+f[0]*s,r[1]*x+u[1]*y+f[1]*s,r[2]*x+u[2]*y+f[2]*s];
}
function mount(seed,model){
  let state=(seed^0x43708e7d)>>>0;
  const signed=scale=>scale*((state=(Math.imul(state,1664525)+1013904223)>>>0)/2147483648-1);
  const angle=()=>signed(model.angle);
  return {axes:basis({pitch:angle(),roll:angle(),yaw:angle()}),
    lever:arm.map(v=>v+signed(model.arm))};
}

const worldTrack={ideal:()=>[0,1,0,0,0,0],at:()=>({pitch:0,roll:0,yaw:0})};

// Sample the already specified head angles in chronological order. For a
// 60 Hz trajectory ending at t, all samples through t need only its prefix.
// The start pose is sustained through the one-second stationary warm-up.
export function forehead(poses,seed,name='normal'){
  if(!poses.length||poses[0].t!==0||!Object.hasOwn(hardware,name)||!Number.isInteger(seed))
    throw Error('Bad head motion or IMU profile');
  const path=poses.map((p,i)=>{
    if(i&&p.t<=poses[i-1].t||![p.t,p.x,p.lean,p.duck,p.roll,p.pitch,p.yaw].every(Number.isFinite))
      throw Error('Invalid head pose');
    return {t:p.t,x:p.x+p.lean,duck:p.duck};
  });
  // Same finite-width acceleration impulses for the body's path as on the
  // chest. Also include linear acceleration from rotating a non-central IMU.
  const centre=bodySpecific(path,worldTrack);
  const {axes,lever}=mount(seed,hardware[name]);
  const initial=basis(poses[0]);
  let prev=axes.map(col=>world(initial,col)),last=world(initial,lever),older=last;
  let cursor=0,when=-Infinity;
  return t=>{
    if(!Number.isFinite(t)||t<=when||t>poses.at(-1).t+1e-8||
       t>0&&Math.abs(t-when-DT)>1e-8)throw Error('Expected 100 Hz head clock');
    when=t;
    while(cursor+1<poses.length&&poses[cursor+1].t<=t+1e-12)cursor++;
    const a=poses[cursor],b=poses[cursor+1];
    const u=b?Math.max(0,(t-a.t)/(b.t-a.t)):0;
    const mix=k=>u?a[k]+u*(b[k]-a[k]):a[k];
    const body=t<=0?initial:basis({pitch:mix('pitch'),roll:mix('roll'),yaw:mix('yaw')});
    const r=axes.map(col=>world(body,col)),pos=world(body,lever);
    const acc=centre(t);
    for(let j=0;j<3;j++)acc[j]+=(pos[j]-2*last[j]+older[j])/(G*DT*DT);
    // Skew part of R(t-dt)^T R(t). Recover body angular rate from
    // sin(theta), not from independent differences of Euler coordinates.
    const wx=(dot(r[1],prev[2])-dot(r[2],prev[1]))*.5;
    const wy=(dot(r[2],prev[0])-dot(r[0],prev[2]))*.5;
    const wz=(dot(r[0],prev[1])-dot(r[1],prev[0]))*.5;
    const q=Math.sqrt(wx*wx+wy*wy+wz*wz);
    const scale=q>1e-9?Math.asin(Math.min(1,q))/(DT*q):HZ;
    prev=r;older=last;last=pos;
    return [dot(r[0],acc),dot(r[1],acc),dot(r[2],acc),wx*scale,wy*scale,wz*scale];
  };
}

// Extra bench option before mounting. Six stationary means on different
// faces. The fitter sees only the measured vectors. Rotations between
// static intervals are excluded and the intervening time is not simulated.
function faces(seed){
  let s=(seed^0x66acace1)>>>0;
  const jitter=()=>((s=(Math.imul(s,1664525)+1013904223)>>>0)/2147483648-1)*.25;
  return Array.from({length:6},(_,i)=>{
    const a=[jitter(),jitter(),jitter()];
    a[i>>1]=i%2?1:-1;
    const g=Math.hypot(...a);
    return a.map(v=>v/g);
  });
}
export function neckRig(poses,seed,{name='normal',unit={}}={}){
  const {kind='walk',wearSeed=seed,offset=0}=unit;
  const chest=bodySpecific(poses,inertialTrack(kind,wearSeed,offset));
  const head=forehead(poses,seed,name);
  const read=(ideal,key)=>name==='ideal'?k=>ideal(k/HZ):sampleIMU(ideal,key);
  const face=faces(seed),means=face.map(()=>[0,0,0]);
  const h=read(t=>t< -1?[...face[Math.floor((Math.round(t*HZ)+700)/100)],0,0,0]:
    head(t),seed^0x4fb34dfb);
  for(let i=0;i<600;i++){
    const z=h(i-700),m=means[Math.floor(i/100)];
    for(let j=0;j<3;j++)m[j]+=z[j]/100;
  }
  return {head:h,chest:read(chest,wearSeed),means};
}
