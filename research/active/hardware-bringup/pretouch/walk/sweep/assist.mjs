// Replay-only harness. None of the fixture simulator, mount program or
// reprojection controls is reachable by the warning policy.
import {panelFrames,planeBias,skewDegrees} from './panel.mjs';
import {course,replay} from './stream.mjs';
import {inertialTrack,sampleIMU} from './imu.mjs';
import {shift} from './shift.mjs';

const cache=new WeakMap();
const fixtures=new Map();
function bias(record,skew){
  const {kind,wearSeed,offset}=record.unit;
  const key=[kind,wearSeed,offset,skew].join('/');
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
  if(!cache.has(record)){
    const {kind,wearSeed,offset}=record.unit;
    // Recreate the same measurement stream, without saving any truth fields
    // in the online estimate. Require bit equality on the original angles.
    const sense=sampleIMU(inertialTrack(kind,wearSeed,offset).ideal,wearSeed);
    const read=shift(sense);
    const series=record.frames.map(({raw,imu})=>{
      const z=read(raw.t);
      for(const k of ['pitch','yaw','roll'])if(z[k]!==imu[k])
        throw Error('Inertial replay mismatch');
      return z;
    });
    cache.set(record,series);
  }
  return cache.get(record);
}

export function assisted(scene,record,mode,quality=false){
  if(!['yaw','panel','drift','fused','skew','tilt'].includes(mode))
    return replay(scene,record,mode,quality);
  const dynamic=['drift','fused','skew'].includes(mode);
  const corrections=dynamic?motionSamples(record):null;
  const fix=mode!=='drift'&&record.frames.length?bias(record,mode==='skew'):null;
  const {poses,calibration}=course(scene);
  const frames=record.frames.map((frame,i)=>{
    const imu={...frame.imu};
    if(fix){
      if(mode!=='tilt')imu.yaw+=fix.yaw;
      if(mode!=='yaw')imu.pitch+=fix.pitch;
    }
    if(corrections){
      const {dx,dy,ds}=corrections[i],p=poses[4*i];
      Object.assign(imu,{x:p.x+dx,y:calibration.height-p.duck-41+dy,s:p.s+16+ds});
    }
    return {...frame,imu};
  });
  const obs=replay(scene,{unit:record.unit,frames},'imu',quality);
  obs.unit.mode=mode;
  return obs;
}
