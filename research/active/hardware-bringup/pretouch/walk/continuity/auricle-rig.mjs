// Synthetic independent ear clips. No glasses. Coordinates: right, up,
// forward (cm). Only this fixture sees the clip fit and scripted motion.
import {basis} from '../sweep/optical.mjs';
import {inertialTrack,estimator,sampleIMU} from '../sweep/imu.mjs';
import {bodySpecific} from '../sweep/body-imu.mjs';
import {fixture as f,frame,blocked,turn} from '../filament/marker-camera.mjs';
import {random} from '../filament/gait.mjs';
import {raster} from '../filament/pixels-camera.mjs';
import {extractSpots} from '../filament/pixels.mjs';

const dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
const diff=(a,b)=>a.map((x,i)=>x-b[i]);
const local=(axes,v)=>axes.map(a=>dot(a,v));

export function project(pose,lens,marks,slide=0){
  const centre=[pose.lean,f.headY,0],rot=basis(pose);
  const {c,axes}=frame(lens,{x:0,y:0,s:0});
  if(slide){
    const rail=basis(lens)[0];
    for(let i=0;i<3;i++)c[i]+=slide*rail[i];
  }
  const eye=local(rot,diff(c,centre));
  const spots=[];
  for(const mark of marks){
    if(blocked(eye,mark,[0,0,0],[10,13.5,11])||
       blocked(eye,mark,[0,-8.2,6.6],[6,4.1,3.1]))continue;
    const q=turn(rot,mark).map((v,i)=>v+centre[i]);
    if(blocked(c,q,[pose.lean*.5,12,0],[7,10,7]))continue;
    const ray=diff(q,c),[x,y,z]=local(axes,ray);
    if(z<=0)continue;
    const u=f.w/2+f.f*x/z,v=f.h/2-f.f*y/z;
    // Flat, downward-facing 9 mm core. Require an apparent minor diameter
    // >= 3 pixels and enough room for the ring extractor's 8-pixel surround.
    if(.9*f.f/z*dot(rot[1],ray)/Math.hypot(...ray)<3||
      u<8||u>=f.w-8||v<8||v>=f.h-8)continue;
    spots.push([u,v]);
  }
  return spots;
}

// Sensitivity grid only. One point can remain useful when both are not visible.
export function scout(){
  const lens=inertialTrack('static',1,4).at(0),out={};
  for(const [name,x,y,z] of [['ear',10.5,-5,0],['clip',10.5,-5,3],['jaw',6,-5,9]]){
    const marks=[-1,1].map(s=>[s*x,y,z]),row=out[name]={n:0,both:0,one:0,neither:0};
    for(const yaw of [-30,-15,0,15,30])for(const pitch of [-10,0,10])
      for(const roll of [-20,0,20])for(const lean of [-8,0,8]){
        const n=project({lean,pitch,roll,yaw},lens,marks).length;
        row.n++;row[['neither','one','both'][n]]++;
      }
  }
  return out;
}

export function earBus(poses,seed,{
  unit={kind:'walk',wearSeed:seed,offset:4},condition='room',railX=0,startLean=null
}={}){
  if(!['room','hard'].includes(condition)||!Number.isInteger(seed)||
    !Number.isFinite(railX)||Math.abs(railX)>4||
    startLean!==null&&(!Number.isFinite(startLean)||Math.abs(startLean)>13))
    throw Error('Invalid ear fixture');
  const hard=condition==='hard',fit=random(seed^0x43205ac9);
  const err=m=>(2*fit()-1)*m*(hard?2:1);
  const half=10.5+err(.35);
  const marks=[-1,1].map(s=>[s*(half+err(.15)),-5+err(.5),3+err(.6)]);
  const rest={lean:err(.3),pitch:err(1.5),roll:err(1),yaw:err(2)};
  if(startLean!==null)rest.lean=startLean;
  const track=inertialTrack(unit.kind,unit.wearSeed,unit.offset);
  const read=estimator(sampleIMU(bodySpecific(poses,track),unit.wearSeed));
  const draw=random(seed^0x5681ac86),drift=[8*draw()-4,8*draw()-4];
  const image=new Uint8Array(f.w*f.h);
  function capture(pose,i,orientation){
    const t=pose.t??0,slide=railX*Math.max(0,Math.min(1,(t-.4)/.2));
    const centres=project(pose,track.at(t),marks,slide);
    const k=(seed^Math.imul(i+1,0x9e3779b9))|0;
    if(random(k^0x4d3bb7cd)()<.5)centres.reverse();
    raster(centres,k,hard&&i>=0?'mixed':'room',drift,image);
    return {orientation,spots:extractSpots(image)};
  }
  const neutral=read(0);
  const zero=Array.from({length:5},(_,i)=>capture(rest,-i-2,neutral));
  const packets=[];
  for(const [j,p] of poses.entries()){
    if(!['t','x','duck','lean','roll','yaw','pitch'].every(k=>Number.isFinite(p[k]))||
       Math.abs(p.t-j/60)>1e-7)throw Error('Expected 60 Hz scripted poses');
    if(j%4)continue;
    const jitter=draw()<.5?0:1;
    if(draw()<.02)continue;
    packets.push({t:p.t,arrival:p.t+(4+jitter)/60,...capture(p,j/4,read(p.t))});
  }
  return {zero,packets};
}

if(import.meta.main)console.log(JSON.stringify(scout()));
