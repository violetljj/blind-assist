// Development only. Keep the historical batch registry unchanged.
import assert from 'node:assert/strict';
import {join} from 'node:path';
import {isMainThread} from 'node:worker_threads';
import {execute,worker,hash} from '../sweep/pool.mjs';
import {batches,cases} from '../filament/cases.mjs';
import {files,render,size} from '../filament/capture.mjs';
import {course} from '../filament/wires.mjs';
import {optics} from '../filament/profiles.mjs';
import {random} from '../filament/gait.mjs';

function draw(plan,groups){
  assert.ok(!Object.hasOwn(batches,'continuity'));
  batches.continuity=plan;
  try{return cases('continuity',groups)}
  finally{delete batches.continuity}
}

export function crossed(seed,n,offset){
  // Independent leaning routes. Change the same physical properties on
  // BOTH sides and check actual continuous contact after modification.
  const entries=draw([seed,0,0,n,0],['edge']),r=random(seed^0x891ce5);
  for(const [i,a] of entries.entries()){
    const h=1+(i>>2)%4,rho=[.02,.05,.08,.12][(i>>4)%4];
    const depth=2+2*Math.floor(r()*4),dy=10+Math.floor(r()*8);
    a.id=offset+i;
    for(const [j,b] of a.scenes.entries()){
      b.id=2*a.id+j;b.group='cross';
      const {cfg,scene,motion}=b.spec;
      assert.equal(scene.length,1);
      Object.assign(scene[0],{y:cfg.height-motion[0].duck-dy,h,rho,d:depth});
      assert.equal(course(b).hit?.part??null,j?null:'head');
    }
  }
  return entries;
}

export function describe(batch){
  const seed=41731109,opt=optics('far.arc.tile');
  assert.ok(['fresh','dense'].includes(batch));
  const dense=batch==='dense';
  if(dense)opt.sub=24;
  const entries=dense?draw([seed,1152,0,0,0],['rod']):draw([seed,1152,576,576,384]);
  if(!dense)entries.push(...crossed(seed+913,576,entries.length));
  const meta={key:batch,opt,size,n:entries.length,
    trials:entries.reduce((s,a)=>s+a.scenes.length,0),
    design:hash(JSON.stringify(entries))};
  return {entries,meta};
}

if(import.meta.main&&isMainThread){
  const [root,batch,command='design']=process.argv.slice(2);
  const {entries,meta}=describe(batch);
  if(command==='design')console.log(meta);
  else{
    const jobs=Number(command);
    assert.ok(Number.isInteger(jobs)&&jobs>0&&jobs<=9);
    await execute({url:import.meta.url,dir:join(root,'records',batch),jobs,
      count:entries.length/size,input:i=>entries.slice(i*size,i*size+size),
      files:files.concat('../continuity/challenge'),meta,payload:meta.opt});
  }
}else if(import.meta.main)worker((entries,opt)=>entries.map(a=>render(a,opt)));
