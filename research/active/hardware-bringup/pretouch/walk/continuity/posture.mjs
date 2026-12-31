import {edges,bodyMotion,cues,zero} from './head.mjs';
import {silhouetteBus} from './silhouette-camera.mjs';
import {inertial} from './inertial.mjs';
import {blendReplay} from './blend.mjs';
export const sources=['head','../filament/bridge','blend','silhouette-reader','silhouette-camera','inertial'];
export const blocks=edges;
export function prepare(entry,i,ctx){
  const motion=bodyMotion(entry,i,ctx),{poses,seed,unit}=motion;
  const streams={centre:zero(motion)};
  const imu=inertial(poses,seed,{unit}),hard=inertial(poses,seed,{unit,condition:'hard'});
  for(const [name,options] of Object.entries({room:{},poor:{condition:'hard'},
    startL:{startLean:-2},startR:{startLean:2},railL:{railX:-2},railR:{railX:2}})){
    const bus=silhouetteBus(poses,seed,{unit,...options});
    const blend=blendReplay(bus,poses.length,imu.cm);
    for(const [s,v] of Object.entries(blend))streams[name+'_'+s]=v;
    if(name==='poor')streams.bothHard=blendReplay(bus,poses.length,hard.cm).mixed;
  }
  return cues(motion,streams);
}
