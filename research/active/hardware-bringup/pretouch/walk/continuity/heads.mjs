import {edges,bodyMotion,cues,zero,originals} from './head.mjs';
import {silhouette} from './silhouette.mjs';
import {earBus} from './auricle-rig.mjs';
import {replayEar} from './auricle.mjs';
import {inertial} from './inertial.mjs';

export const sources=['head','../filament/bridge','silhouette','silhouette-reader','silhouette-camera',
  'inertial','auricle','auricle-rig'];
export const blocks=edges;
export function prepare(entry,i,ctx){
  const motion=bodyMotion(entry,i,ctx),{poses,seed,unit}=motion;
  const streams={centre:zero(motion),...originals(motion)};
  for(const condition of ['room','hard']){
    const suffix=condition==='room'?'':'Hard',options={unit,condition};
    const bus=earBus(poses,seed,options);
    streams['ears'+suffix]=replayEar(bus,poses.length);
    streams['both'+suffix]=replayEar(bus,poses.length,{single:false});
    streams['imu'+suffix]=inertial(poses,seed,options);
    streams['outline'+suffix]=silhouette(poses,seed,options);
  }
  return cues(motion,streams);
}
