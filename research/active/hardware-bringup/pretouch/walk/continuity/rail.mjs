// Both optical heads on a common rail. The IMU stays with the carrier.
// Only the renderer and attribution transform know the extra translation.
import {basis} from '../sweep/optical.mjs';
import {inertialTrack} from '../sweep/imu.mjs';
import {slotLag} from '../sweep/acquisition.mjs';
import {extraChannel} from '../filament/crop.mjs';
import {validate} from '../filament/shoot.mjs';
import {course} from '../filament/wires.mjs';

export function shiftAt(lens,t,cm){
  const d=cm*Math.max(0,Math.min(1,(t-.4)/.2));
  return basis(lens)[0].map(v=>v*d);
}

// Same 4 slots and 3 pose samples per slot as shoot.mjs, chest only.
export function onRail(entry,j,opt,cm){
  const scene=entry.scenes[j],u=entry.unit,profile=validate(opt);
  if(scene.group!=='edge'||profile.mount!=='chest'||profile.weak!=='tile'||Math.abs(cm)>4)
    throw Error('Expected chest edge control');
  const {cfg,boxes,poses}=course(scene),{height}=cfg;
  const {pitch,exposure,hz,gain}=profile;
  const wear=inertialTrack(u.kind,u.wearSeed,u.offset+pitch-6);
  const sense=extraChannel({...cfg,...profile,power:cfg.power*gain,seed:u.seed,
    ambient:u.ambient,dual:true,quality:true},boxes);
  function at(t,i){
    t=Math.max(t,0);
    while(i&&poses[i-1].t>t)i--;
    const b=poses[i],a=i?poses[i-1]:b,f=i?(t-a.t)/(b.t-a.t):1;
    const value=k=>b.t===t?b[k]:a[k]+f*(b[k]-a[k]);
    const lens=wear.at(t),{dx,dy,ds,pitch,yaw,roll}=lens;
    const [x,y,s]=shiftAt(lens,t,cm);
    return {t,x:value('x')+dx+x,y:height-value('duck')-41+dy+y,
      s:value('s')+16+ds+s,pitch,yaw,roll};
  }
  const frames=[];
  for(let i=0;i<poses.length;i+=60/hz){
    const {t}=poses[i],camera=at(t,i),samples=[];
    for(let slot=0;slot<4;slot++)for(const k of [5,3,1]){
      const end=t-slotLag(slot,exposure);
      samples.push({...at(end-exposure/1000*k/6,i),slot});
    }
    const old=entry.records[j].frames[frames.length];
    if(old.raw.t!==t)throw Error('Unmatched IMU');
    const raw=sense(camera,frames.length,samples);
    frames.push({raw,measured:old.measured});
  }
  return {frames,times:{},offset:t=>shiftAt(wear.at(t),t,cm)};
}
