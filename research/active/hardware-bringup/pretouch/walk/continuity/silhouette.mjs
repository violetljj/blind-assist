import {silhouetteBus} from './silhouette-camera.mjs';
import {receiver} from './silhouette-reader.mjs';

export function replaySilhouette({zero,packets},count){
  const {tick}=receiver(zero);
  let cursor=0;
  const cm=[],ok=[];
  for(let i=0;i<count;i++){
    const now=i/60,p=packets[cursor];
    const v=tick(now,p&&p.arrival<=now+1e-8?packets[cursor++]:null);
    cm.push(v.cm);ok.push(v.ok);
  }
  return {cm,ok};
}

export function silhouette(poses,seed,options={}){
  return replaySilhouette(silhouetteBus(poses,seed,options),poses.length);
}
