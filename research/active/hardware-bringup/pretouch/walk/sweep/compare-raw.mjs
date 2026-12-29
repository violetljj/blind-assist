// Coverage of extra measurements, independent of any alert threshold.
import {join} from 'node:path';
import {ok,deepStrictEqual} from 'node:assert';
import {read,open} from './pool.mjs';
import {course} from './stream.mjs';

export function compareRaw(root,stage,previous){
  const dir=join(root,'records',stage),{manifest,run}=open(dir);
  const reference=previous&&join(root,'records',previous);
  ok(manifest.meta.dual);
  if(reference)ok(open(reference).manifest.meta.design===manifest.meta.design);
  const rows=new Map();
  for(let i=0;i<run.count;i++){
    const old=reference&&read(reference,i);
    for(const [j,{scene,record}] of read(dir,i).entries()){
      const {frames,unit}=record;
      if(old){
        const original=old[j];
        deepStrictEqual(original.scene,scene);
        deepStrictEqual(original.record.unit,unit);
        ok(frames.length===original.record.frames.length);
        for(let t=0;t<frames.length;t++){
          const {secondary,secondarySignal,...raw}=frames[t].raw;
          deepStrictEqual({...frames[t],raw},original.record.frames[t]);
        }
      }
      const {stop,calibration}=course(scene);
      const early=stop-.8-calibration.delay/1000;
      const key=scene.family+'|'+scene.positive;
      if(!rows.has(key))rows.set(key,{family:scene.family,positive:scene.positive,n:0,
        frames:0,primary:0,extra:0,near:0,solo:0,trips:0,early:0});
      const row=rows.get(key);
      row.n++;
      let seen=false,inTime=false;
      for(const {raw} of frames){
        row.frames++;
        for(let k=0;k<64;k++){
          const a=raw.depth[k],b=raw.secondary[k];
          if(a)row.primary++;
          if(!b)continue;
          row.extra++;seen=true;
          if(raw.t<=early+1e-8)inTime=true;
          if(!a)row.solo++;
          else if(b<a)row.near++;
        }
      }
      if(seen)row.trips++;
      if(inTime)row.early++;
    }
  }
  return {stage,checkedAgainst:previous,digest:run.digest,rows:[...rows.values()]};
}
if(import.meta.main)console.log(JSON.stringify(compareRaw(...process.argv.slice(2)),null,1));
