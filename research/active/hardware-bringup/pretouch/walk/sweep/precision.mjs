// Same discrete decision, attribution, activation threshold and every time.
// Only allow sub-picounit differences in floating-point peak magnitudes.
import {isDeepStrictEqual as equal} from 'node:util';
import {THRESHOLD} from '../engine.mjs';

export const deltaCounts=()=>({rows:0,peak:0,earlyPeak:0,max:0});
export function agreement(now,prior,counts){
  if(equal(now,prior))return true;
  if(now.length!==prior.length)return false;
  for(const [k,row] of now.entries()){
    const saved=prior[k];
    if(equal(row,saved))continue;
    let other=false;
    for(const key of ['peak','earlyPeak'])if(!Object.is(row[key],saved[key])){
      const a=row[key],b=saved[key],diff=Math.abs(a-b);
      if(!Number.isFinite(diff)||diff>1e-12||(a>=THRESHOLD)!==(b>=THRESHOLD))return false;
      counts[key]++;counts.max=Math.max(counts.max,diff);other=true;
    }
    if(!other||!equal({...row,peak:saved.peak,earlyPeak:saved.earlyPeak},saved))return false;
    counts.rows++;
  }
  return true;
}
