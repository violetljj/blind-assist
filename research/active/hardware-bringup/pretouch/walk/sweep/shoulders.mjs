// Final 52 geometry pairs, before any photon draw. Deliberately target
// glancing shoulder contact: 0..4 cm lateral entry at the last pre-contact tick.
import {randomPairs} from './random.mjs';
import {course} from './stream.mjs';

export function shoulders(){
  const rows=randomPairs(2048,3517811);
  const scenes=[],units=[],count={left:0,right:0};
  let state=3953711;
  const random=()=>((state=(Math.imul(1664525,state)+1013904223)>>>0)/4294967296);
  for(let k=0;k<rows.length;k+=2){
    const item=rows[k];
    if(!['高垂板','错层肩箱','肩侧凸箱'].includes(item.family))continue;
    const {poses,hit}=course(item);
    if(!Object.hasOwn(count,hit.part)||count[hit.part]===26)continue;
    const target=item.spec.scene[0],p=poses.at(-1);
    // Reference the last 60 Hz pose before contact, not the later path.
    const intrusion=26+target.w/2-Math.abs(target.x-p.x);
    if(intrusion<=0||intrusion>4+1e-8)continue;
    const kind=count[hit.part]++%2?'rough':'walk';
    const cfg={kind,rho:target.rho,ambient:Math.round(2+83*random()**2),
      seed:Math.floor(random()*2**30),wearSeed:Math.floor(random()*2**30),
      offset:+(random()*5-2.5).toFixed(3)};
    for(const source of [item,rows[k+1]]){
      const id=scenes.length;
      scenes.push({...source,id,group:'shoulder'});
      units.push({id,...cfg});
    }
    if(scenes.length===104)break;
  }
  if(scenes.length!==104)throw Error('Not enough glancing shoulder pairs');
  return {scenes,units};
}
