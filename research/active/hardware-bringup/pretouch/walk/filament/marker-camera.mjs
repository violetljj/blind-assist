// Synthetic centroid camera, not a detector or hardware specification.
// Chest-local right/up/forward in cm; same Euler order as the ToF.
import {basis} from '../sweep/optical.mjs';
import {inertialTrack,estimator,sampleIMU} from '../sweep/imu.mjs';
import {bodySpecific} from '../sweep/body-imu.mjs';

const W=320,H=240,F=160/Math.tan(42*Math.PI/180);
export const fixture=Object.freeze({
  w:W,h:H,f:F,forward:16,lift:1,tilt:95,headY:27.5,markerZ:10.5,halfSpan:7.5
});
// Even "ideal" includes field of view, self-occlusion, moving mount
// and the noisy chest IMU. Only the extra camera is idealized.
const profiles={
  ideal:{scatter:0,noise:0,hide:0,skip:0,burst:0,ghost:0,exposure:0,lag:0},
  normal:{scatter:1,noise:.45,hide:.04,skip:.02,burst:.008,ghost:.02,exposure:8,lag:4},
  stress:{scatter:3,noise:1.2,hide:.14,skip:.07,burst:.035,ghost:.09,exposure:15,lag:7}
};
function random(seed){
  return ()=>{
    seed=seed+0x6d2b79f5|0;
    let t=Math.imul(seed^seed>>>15,1|seed);
    t^=t+Math.imul(t^t>>>7,t|61);
    return ((t^t>>>14)>>>0)/4294967296;
  };
}
const dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
const diff=(a,b)=>[a[0]-b[0],a[1]-b[1],a[2]-b[2]];
export const turn=(axes,[x,y,z])=>axes[0].map((_,k)=>x*axes[0][k]+y*axes[1][k]+z*axes[2][k]);
const local=(axes,d)=>[dot(axes[0],d),dot(axes[1],d),dot(axes[2],d)];

// R_world_housing * R_housing_camera. The camera sits 1 cm above the ToF.
export function frame(attitude,error=null){
  const axes=basis(attitude);
  const localCamera=basis({pitch:fixture.tilt+(error?.pitch??0),
    roll:error?.roll??0,yaw:error?.yaw??0});
  const c=axes[1].map(v=>v*fixture.lift);
  c[2]+=fixture.forward;
  if(error){
    c[0]+=attitude.dx+error.x;
    c[1]+=attitude.dy+error.y;
    c[2]+=attitude.ds+error.s;
  }
  return {c,axes:localCamera.map(d=>turn(axes,d))};
}

function setup(seed,scale){
  const draw=random(seed^0x33cc2df9);
  const err=m=>m*scale*(2*draw()-1);
  const camera={pitch:err(1.5),roll:err(1),yaw:err(1),x:err(.25),y:err(.25),s:err(.25),
    f:F*(1+err(.015)),cx:err(1),cy:err(1),radial:err(.015)};
  const dx=err(.4),dy=err(.5),dz=err(.7),half=fixture.halfSpan+err(.2);
  const marks=[-1,1].map(sign=>[sign*half+dx,dy+err(.1),fixture.markerZ+dz+err(.1)]);
  const zero={lean:err(.5),pitch:err(2),roll:err(1.5),yaw:err(3)};
  return {camera,marks,zero};
}

// Segment-vs-ellipsoid, including an endpoint inside the body.
export function blocked(a,b,o,r){
  let dd=0,ad=0,aa=0;
  for(let i=0;i<3;i++){
    const x=(a[i]-o[i])/r[i],d=(b[i]-a[i])/r[i];
    dd+=d*d;ad+=x*d;aa+=x*x;
  }
  const t=dd>0?Math.max(0,Math.min(1,-ad/dd)):0;
  return aa+t*(2*ad+t*dd)<=1;
}

function project(pose,lens,fit){
  const centre=[pose.lean,fixture.headY,0],rot=basis(pose);
  const {camera:k,marks}=fit,{c,axes}=frame(lens,k);
  const eye=local(rot,diff(c,centre));
  return marks.map(mark=>{
    // Rotating head ellipsoid, forward chin volume and torso-frame neck.
    if(blocked(eye,mark,[0,0,0],[10,13.5,11])||
      blocked(eye,mark,[0,-8.2,6.6],[6,4.1,3.1]))return 'face';
    const q=turn(rot,mark).map((v,i)=>v+centre[i]);
    if(blocked(c,q,[pose.lean*.5,12,0],[7,10,7]))return 'neck';
    const ray=diff(q,c),[x,y,z]=local(axes,ray);
    if(z<=0)return 'frame';
    // Visible side faces down. Approximate minor-axis spot diameter.
    const cosine=dot(rot[1],ray)/Math.hypot(...ray);
    const d=.9*k.f/z;
    if(cosine*d<3)return 'size';
    const f=k.f*(1+k.radial*(x*x+y*y)/(z*z));
    const u=W/2+k.cx+f*x/z,v=H/2+k.cy-f*y/z;
    if(u<d/2||u>=W-d/2||v<d/2||v>=H-d/2)return 'frame';
    return {u,v};
  });
}

function earlier(a,b,dt){
  const fraction=Math.min(1,dt/(b.t-a.t)),out={};
  for(const k of ['lean','pitch','roll','yaw'])out[k]=b[k]+fraction*(a[k]-b[k]);
  return out;
}

const rounded=(v,scale)=>scale?Math.round(v*2)/2:v;
const bump=(stats,k)=>{if(stats)stats[k]=(stats[k]??0)+1};
function expose(end,start,seed,p,stats){
  const draw=random(seed);
  const noise=()=>p.noise*(draw()+draw()+draw()+draw()-2)*Math.sqrt(3);
  const blobs=[];
  for(let i=0;i<2;i++){
    const a=start[i],b=end[i],drop=draw()<p.hide,du=noise(),dv=noise();
    if(typeof a==='string'||typeof b==='string'){
      bump(stats,typeof b==='string'?b:a);
      continue;
    }
    if(Math.hypot(b.u-a.u,b.v-a.v)>7){bump(stats,'blur');continue}
    if(drop){bump(stats,'miss');continue}
    const u=rounded((a.u+b.u)/2+du,p.scatter),v=rounded((a.v+b.v)/2+dv,p.scatter);
    if(u<0||u>=W||v<0||v>=H){bump(stats,'frame');continue}
    blobs.push([u,v]);
  }
  if(draw()<p.ghost){
    blobs.push([Math.floor(draw()*W),Math.floor(draw()*H)]);
    bump(stats,'glint');
  }
  // No identity, real bearing, motion, mounting error or shape is sent.
  if(draw()<.5)blobs.reverse();
  return blobs;
}

// The only function which reads scripted motion. The output mimics a small
// sensor bus: time-stamped, delivered centroid lists and measured angles.
export function images(poses,seed,profile='normal',stats=null){
  const {name,unit={kind:'walk',wearSeed:seed,offset:0}}=
    typeof profile==='string'?{name:profile}:profile;
  if(!Array.isArray(poses)||!Number.isInteger(seed)||!Object.hasOwn(profiles,name))
    throw Error('Invalid marker simulation inputs');
  for(const [i,row] of poses.entries()){
    if(!['t','x','duck','lean','pitch','roll','yaw'].every(k=>Number.isFinite(row[k]))||
      Math.abs(row.t-i/60)>1e-7)throw Error('Expected regular 60 Hz head poses');
  }
  const p=profiles[name],fit=setup(seed,p.scatter);
  const track=inertialTrack(unit.kind,unit.wearSeed,unit.offset);
  const measured=estimator(sampleIMU(bodySpecific(poses,track),unit.wearSeed));
  const rest=project(fit.zero,track.at(0),fit),orientation=measured(0);
  const zero=Array.from({length:5},(_,k)=>({orientation,
    spots:expose(rest,rest,(seed^0x17ab19)+k,p,null)}));
  const draw=random(seed^0x51f7e03),packets=[];
  let dropout=0;
  for(let i=0;i<poses.length;i+=4){
    const b=poses[i],t=b.t;
    const angles=measured(t);
    const begin=draw()<p.burst,skip=draw()<p.skip;
    const lag=p.lag+(p.lag&&draw()<.5?1:0);
    if(begin)dropout=p.scatter===1?2:4;
    bump(stats,'frames');
    if(dropout||skip){
      if(dropout)dropout--;
      bump(stats,'dropped');continue;
    }
    const end=project(b,track.at(t),fit),dt=p.exposure/1000;
    const start=i&&dt?project(earlier(poses[i-1],b,dt),track.at(t-dt),fit):end;
    const spots=expose(end,start,(seed^0xfb310eb)+i,p,stats);
    packets.push({t,arrival:t+lag/60,orientation:angles,spots});
  }
  return {zero,packets};
}
