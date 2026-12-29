// Acquire once; an algorithm sees only sensor samples after frame close.
// The true pose, object list and first compatible echo are offline metadata.
import {course} from './wires.mjs';
import {basis,createOptical} from '../sweep/optical.mjs';
import {profiles,slotLag} from '../sweep/acquisition.mjs';
import {inertialTrack,sampleIMU,estimator} from '../sweep/imu.mjs';
import {bodySpecific} from '../sweep/body-imu.mjs';
import {tracer} from '../sweep/visibility.mjs';
import {forehead} from './neck-rig.mjs';
import {gait} from './gait.mjs';
import {createWeak,mergeWeak} from './weak.mjs';
import {extraChannel} from './crop.mjs';

const deg=180/Math.PI;
const world=(m,q)=>q.map((_,j)=>q[0]*m[0][j]+q[1]*m[1][j]+q[2]*m[2][j]);
const angle=([r,u,f])=>({pitch:Math.atan2(f[1],Math.hypot(f[0],f[2]))*deg,
  yaw:Math.atan2(f[0],f[2])*deg,roll:Math.atan2(r[1],u[1])*deg});
const headArm=[0,3.5,16];
const compose=(a,b)=>b.map(c=>world(a,c));

export function rigidOrigin(tilt){
  const arm=world(basis({pitch:-tilt}),headArm);
  return measured=>{
    const [x,y,z]=world(basis(measured),arm);
    return [x,y-13.5,z];
  };
}
export function validate(opt={}){
  const {hz=15,pitch=6,mount='chest',gain=1,exposure=12,sub=12,weak=false}=opt;
  const order=opt.order??'field';
  if(Object.keys(opt).some(k=>!['hz','pitch','mount','gain','exposure','sub','weak','order'].includes(k))||
    !['field','bands'].includes(order)||
    ![6,10,12,15].includes(hz)||![8,12,16,24,32,48].includes(sub)||!['chest','forehead','rigid'].includes(mount)||
    !Number.isFinite(pitch)||Math.abs(pitch)>24||![true,false,'tile'].includes(weak)||!(gain>0&&gain<=1)||
    !Number.isInteger(exposure)||exposure<2||4*exposure+3>=1000/hz)throw Error('Bad optical profile');
  return {hz,pitch,mount,gain,exposure,sub,weak,slots:profiles[order].slots};
}
export const standard=Object.freeze({pitch:6,hz:15,exposure:12});
function rig(track,u,opt){
  const {height}=track.cfg,{pitch,mount}=opt,{wearSeed,kind}=u;
  const head=mount!=='chest',turn=mount==='forehead';
  const poses=turn?gait(track.poses,u.moveSeed,u.gait):track.poses;
  const wear=inertialTrack(kind,wearSeed,u.offset+pitch-6);
  const start=wear.at(0);
  const lens=basis(start);
  // Rigid forehead control retains base walking displacement without a glance.
  const origin=head?poses.map(p=>({...p,x:p.x+p.lean})):poses;
  const sense=turn?forehead(poses,u.auxSeed,'ideal'):bodySpecific(origin,wear);
  const measure=estimator(sampleIMU(turn?t=>{
    // Transform the six ideal channels into the installed camera axes
    // before applying digitisation and bias, not after estimating angles.
    const sample=sense(t);
    const dot=(v,j)=>v[0]*sample[j]+v[1]*sample[j+1]+v[2]*sample[j+2];
    return [0,3].flatMap(j=>lens.map(v=>dot(v,j)));
  }:sense,wearSeed));
  function at(t,i){
    t=Math.max(0,t);
    let j=i;
    while(j>0&&poses[j-1].t>t)j--;
    const b=poses[j],a=j?poses[j-1]:b,f=j?(t-a.t)/(b.t-a.t):1;
    const value=k=>b.t===t?b[k]:a[k]+f*(b[k]-a[k]);
    const x=value('x')+(head?value('lean'):0),y=height-value('duck'),z=value('s');
    if(turn){
      const m=basis({pitch:value('pitch'),yaw:value('yaw'),roll:value('roll')});
      const [dx,dy,ds]=world(m,headArm);
      return {t,x:x+dx,y:y-13.5+dy,s:z+ds,...angle(compose(m,lens))};
    }
    const {dx,dy,ds,pitch,yaw,roll}=wear.at(t);
    return {t,x:x+dx,y:y-(head?10:41)+dy,s:z+16+ds,pitch,yaw,roll};
  }
  return {measure,at};
}

export function shoot(scene,u,opt={}){
  const profile=validate(opt);
  const track=course(scene),{cfg,boxes,poses}=track;
  const {exposure,hz,gain,weak}=profile;
  const config={...cfg,...profile,power:cfg.power*gain,seed:u.seed,ambient:u.ambient,dual:true,quality:true};
  const sense=(weak==='tile'?extraChannel:weak?createWeak:createOptical)(config,boxes);
  const {at,measure}=rig(track,u,profile);
  const trace=scene.positive&&scene.group==='rod'?tracer(boxes,profile):null;
  const times={},frames=[];
  for(let i=0;i<poses.length;i+=60/hz){
    const {t}=poses[i],camera=at(t,i),samples=[];
    for(let slot=0;slot<4;slot++){
      const end=t-slotLag(slot,exposure);
      for(const k of [5,3,1])samples.push({...at(end-exposure/1000*k/6,i),slot});
    }
    const raw=sense(camera,frames.length,samples);
    frames.push({raw,measured:measure(t)});
    if(trace){
      if(times.main===undefined){
        const stage=trace(raw,samples);
        if(stage==='primary')times.main=t;
        if(stage==='primary'||stage==='secondaryOnly')times.dual??=t;
        if(!['noRay','occluded'].includes(stage))times.visible??=t;
      }
      if(weak)for(const tag of Object.keys(raw.weak)){
        if(times[tag]!==undefined)continue;
        if(raw.weak[tag].length===0){
          if(times.main===t)times[tag]=t;
        }else if(trace(mergeWeak(raw,tag),samples)==='primary')times[tag]=t;
      }
    }
  }
  return {frames,times};
}
