import {edges,bodyMotion,cues,zero} from './head.mjs';
import {silhouette} from './silhouette.mjs';
export const sources=['head','../filament/bridge','silhouette','silhouette-reader','silhouette-camera'];
export const blocks=edges;
export function prepare(entry,i,ctx){
  const motion=bodyMotion(entry,i,ctx),{poses,seed,unit}=motion;
  const scan=opt=>silhouette(poses,seed,{unit,...opt});
  return cues(motion,{centre:zero(motion),outline:scan({}),poor:scan({condition:'hard'}),
    reverse:scan({condition:'flip'}),left:scan({railX:-2}),right:scan({railX:2}),
    startL:scan({startLean:-2}),startR:scan({startLean:2})});
}
