// Development after a known failure of the locked reader. Do not reopen
// the first set of new draws. Draw another set with continuous background.
import {join} from 'node:path';
import assert from 'node:assert/strict';
import {isMainThread} from 'node:worker_threads';
import {execute,worker,hash} from '../sweep/pool.mjs';
import {files,render,size} from '../filament/capture.mjs';
import {batches,cases} from '../filament/cases.mjs';
import {optics} from '../filament/profiles.mjs';
import {random} from '../filament/gait.mjs';
import {crossed} from './challenge.mjs';

export function design(){
  const seed=37042027;
  let entries;
  assert.ok(!Object.hasOwn(batches,'calibrate'));
  batches.calibrate=[seed,1152,576,0,384];
  try{entries=cases('calibrate')}
  finally{delete batches.calibrate}
  entries.push(...crossed(seed+913,576,entries.length));
  const r=random(seed+4453);
  for(const {unit} of entries){
    const old=unit.ambient;
    unit.ambient=old<5?r()*3:old<20?5+14*r():22+30*r();
  }
  const opt=optics('far.arc.tile'),meta={key:'calibration',size,n:entries.length,opt,
    trials:entries.reduce((s,x)=>s+x.scenes.length,0),design:hash(JSON.stringify(entries))};
  assert.equal(meta.trials,4992);
  return {entries,meta};
}
if(import.meta.main&&isMainThread){
  const [out,command='design']=process.argv.slice(2),{entries,meta}=design();
  if(command==='design')console.log(meta);
  else{
    const jobs=Number(command);
    assert.ok(jobs<=9);
    await execute({url:import.meta.url,dir:join(out,'records','calibration'),
      jobs,files:files.concat('../continuity/challenge','../continuity/calibrate'),
      meta,payload:meta.opt,count:entries.length/size,
      input:i=>entries.slice(i*size,i*size+size)});
  }
}else if(import.meta.main)worker((entries,opt)=>entries.map(a=>render(a,opt)));
