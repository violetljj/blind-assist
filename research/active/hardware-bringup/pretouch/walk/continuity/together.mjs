// Four-way head x weak evaluation. No condition flag reaches a receiver.
import {bodyMotion,cues,zero} from './head.mjs';
import {selected,sources as echo} from './selected.mjs';
import {silhouetteBus} from './silhouette-camera.mjs';
import {inertial} from './inertial.mjs';
import {blendReplay} from './blend.mjs';
export const sources=[...echo,'selected','head','../filament/bridge','silhouette-camera',
  'silhouette-reader','inertial','blend'];
export const channels={three:selected()};
export function prepare(entry,i,ctx){
  const state=bodyMotion(entry,i,ctx),{poses,seed,unit}=state;
  const imu=inertial(poses,seed,{unit});
  const read=condition=>blendReplay(silhouetteBus(poses,seed,{unit,condition}),poses.length,imu.cm);
  const room=read('room'),hard=read('hard');
  return cues(state,{centre:zero(state),outline:room.cm,limited:room.limited,imu,
    hybrid:room.mixed,poor:hard.limited,backup:hard.mixed});
}
