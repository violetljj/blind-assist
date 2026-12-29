// Replay-only harness. None of the fixture simulator, mount program or
// reprojection controls is reachable by the warning policy.
import {panelFrames,planeBias,skewDegrees} from './panel.mjs';
import {course,replay} from './stream.mjs';
import {inertialTrack,sampleIMU} from './imu.mjs';
import {shift} from './shift.mjs';
import {disturbed} from './body-imu.mjs';
import {mountInputs} from './acquisition.mjs';
const contaminated=new WeakMap();

const cache=new WeakMap();
const fixtures=new Map();
function bias(record,skew){
  const {kind,wearSeed,offset}=record.unit;
  const key=[kind,wearSeed,offset,skew,record.profile?.head?.pitch].join('/');
  if(!fixtures.has(key)){
    const {actual,imu}=record.frames[0];
    if(actual.t!==0)throw Error('Panel requires pre-walk rest');
    const input=panelFrames(actual,wearSeed^0x4bddfe3,skew?skewDegrees(wearSeed):0);
    const correction=planeBias(input,imu);
    if(fixtures.size>=192)fixtures.delete(fixtures.keys().next().value);
    fixtures.set(key,correction??{pitch:0,yaw:0});
  }
  return fixtures.get(key);
}

function motionSamples(record){
  if(!cache.has(record.frames)){
    const {wearSeed}=record.unit;
    // Recreate the same measurement stream, without saving any truth fields
    // in the online estimate. Require bit equality on the original angles.
    const sense=sampleIMU(inertialTrack(...mountInputs(record.unit,record.profile)).ideal,wearSeed);
    const read=shift(sense);
    const series=record.frames.map(({raw,imu})=>{
      const z=read(raw.t);
      for(const k of ['pitch','yaw','roll'])if(z[k]!==imu[k])
        throw Error('Inertial replay mismatch');
      return z;
    });
    cache.set(record.frames,series);
  }
  return cache.get(record.frames);
}

export function assisted(scene,record,mode,quality=false){
  // Optional diagnostic. Keep the panel-derived pitch, vary only the
  // startup yaw correction. Both movement and board heading remain hidden.
  const weighted=/^(bodyPanel|bodyCrooked|bodyGuard|bodySkew)(0|50|100)$/.exec(mode);
  const base=weighted?.[1]??mode;
  const weight=weighted?Number(weighted[2])/100:1;
  const affected=['body','bodyPanel','bodyShift','bodyGuard','bodyOpen','bodySkew'].includes(base)||
    (base==='bodyCrooked'&&!!weighted);
  if(!affected&&!['yaw','panel','drift','fused','skew','tilt'].includes(mode))
    return replay(scene,record,mode,quality);
  if(affected&&!contaminated.has(record.frames))
    contaminated.set(record.frames,disturbed(scene,record));
  const stream=affected?contaminated.get(record.frames):null;
  const dynamic=['drift','fused','skew','bodyShift','bodyGuard','bodyOpen','bodySkew'].includes(base);
  const corrections=dynamic?stream??motionSamples(record):null;
  const fixture=!['drift','body','bodyOpen'].includes(mode);
  const fix=fixture&&record.frames.length?bias(record,['skew','bodySkew','bodyCrooked'].includes(base)):null;
  const {poses,calibration}=course(scene);
  const head=record.profile?.head;
  const frames=record.frames.map((frame,i)=>{
    const {pitch,roll,yaw}=stream?stream[i]:frame.imu;
    const imu={pitch,roll,yaw};
    if(fix){
      if(mode!=='tilt')imu.yaw+=weight*fix.yaw;
      if(mode!=='yaw')imu.pitch+=fix.pitch;
    }
    if(corrections){
      const {dx,dy,ds}=corrections[i],p=poses[4*i];
      // Reject implausible multi-centimetre translations as a unit; do not
      // saturate each component into a new, apparently credible correction.
      const guarded=affected&&mode!=='bodyShift';
      if(!guarded||Math.hypot(dx,dy,ds)<=3.5)
        Object.assign(imu,{x:p.x+(head?p.lean:0)+dx,
          y:calibration.height-p.duck-(head?10:41)+dy,s:p.s+16+ds});
    }
    return {...frame,imu};
  });
  const obs=replay(scene,{...record,frames},'imu',quality);
  obs.unit.mode=mode;
  return obs;
}
