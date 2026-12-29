// Optional bench fixture, separate from the route. No true orientation or
// simulated surface parameters reach the normal estimator.
import {createOptical,project} from './optical.mjs';

const DEG=180/Math.PI;
const origin={x:0,y:0,s:0};

export function panelFrames(actual,seed,misalignment=0){
  const sense=createOptical({noise:true,seed,ambient:12},[
    {x:0,y:0,s:122,w:200,h:200,d:4,rho:.35}
  ]);
  const camera={...origin,pitch:actual.pitch,roll:actual.roll,yaw:actual.yaw-misalignment};
  return Array.from({length:5},(_,i)=>sense({...camera,t:-.4+i/15},i));
}

// Reject poor or nearly 1-D fits. A flat, *wrongly oriented* panel cannot
// be rejected by this test. Its angle is an explicit sensitivity variable.
export function planeBias(frames,initial){
  const points=frames.flatMap(f=>project(f,{...origin,...initial}).points);
  if(points.length<80)return null;
  let x=0,y=0,z=0,xx=0,yy=0,xy=0,xz=0,yz=0;
  for(const [a,b,c] of points){x+=a;y+=b;z+=c}
  const n=points.length;
  x/=n;y/=n;z/=n;
  for(const [a,b,c] of points){
    const dx=a-x,dy=b-y,dz=c-z;
    xx+=dx*dx;yy+=dy*dy;xy+=dx*dy;xz+=dx*dz;yz+=dy*dz;
  }
  const det=xx*yy-xy*xy;
  if(det<10000*n*n)return null;
  const u=(xz*yy-yz*xy)/det,v=(yz*xx-xz*xy)/det;
  let err=0;
  for(const [a,b,c] of points)err+=(u*(a-x)+v*(b-y)-(c-z))**2;
  const rms=Math.sqrt(err/n);
  if(rms>3||!Number.isFinite(u+v+rms)||Math.hypot(u,v)>.2)return null;
  return {yaw:Math.atan(u)*DEG,pitch:Math.atan(v)*DEG,rms};
}

// Deliberately independent of the gait harmonics / the true alignment.
export function skewDegrees(seed){
  const v=Math.imul(seed^0x37d2139,0x935ab07b);
  return 4*((v^(v>>>15))>>>0)/4294967296-2;
}
