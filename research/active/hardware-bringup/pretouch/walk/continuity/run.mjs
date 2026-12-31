// Bounded replay, immutable parent input and fixed primary model.
import assert from 'node:assert/strict';
import {join} from 'node:path';
import {isMainThread,workerData} from 'node:worker_threads';
import {open,read,execute,worker} from '../sweep/pool.mjs';
import {files,loadModel} from '../filament/scores.mjs';
import {expected} from '../sweep/choices.mjs';
import {evaluate} from './evaluate.mjs';

const keys={dev:'main-all-far.arc.tile',dim:'main-all-near.arc.tile',
  wire:'main-wire-far.audit.tile',fresh:'fresh',dense:'dense'};
const study=async name=>{
  if(!/^[a-z]+$/.test(name))throw Error('Invalid study');
  return import('./'+name+'.mjs');
};
async function launch(){
  const [old,out,source,name,n='8']=process.argv.slice(2);
  assert.ok(Object.hasOwn(keys,source));
  const jobs=Number(n);
  assert.ok(Number.isInteger(jobs)&&jobs>0&&jobs<=9);
  const archived=['dev','dim','wire'].includes(source),key=keys[source];
  const dir=join(archived?old:out,'records',key),ref=archived?join(old,'transport',key):null;
  const {manifest,run}=open(dir),{opt,size}=manifest.meta;
  assert.equal(manifest.meta.key,key);
  assert.deepEqual([opt.hz,opt.pitch,opt.exposure,opt.weak],[10,10,22,'tile']);
  const baseline=ref?open(ref):null;
  if(ref){
    assert.equal(baseline.manifest.meta.source,run.digest);
    assert.deepEqual(baseline.manifest.meta.clocks.fastTrim,[10,66]);
  }
  const config=await study(name);
  const blocks=config.blocks?config.blocks(source,size,run.count):Array.from({length:run.count},(_,i)=>i);
  assert.equal(blocks.length,new Set(blocks).size);
  assert.ok(blocks.length&&blocks.every(i=>Number.isInteger(i)&&i>=0&&i<run.count));
  const model=loadModel(join(old,'..','sweep-20261230'));
  const sources=files.concat('../filament/transport',
    ...['run','chain','evaluate',name,...config.sources].map(k=>'../continuity/'+k));
  const meta={name,source,blocks,opt,size,key,delay:66,input:run.digest,db:expected.db,
    original:baseline?.run.digest??null,design:manifest.meta.design};
  await execute({url:import.meta.url,dir:join(out,source,name),jobs,count:blocks.length,
    files:[...new Set(sources)],meta,input:i=>blocks[i],payload:{dir,ref,opt,model,name,source}});
}

function compute(a,i,ctx,config){
  const {heads,diagnostics,modify}=config.prepare?.(a,i,ctx)??{};
  const row=evaluate(a,i,ctx,config.channels??{},heads,modify);
  const alarms=row.views.run.alarms;
  assert.ok(Object.keys(alarms).length<=40);
  // Same-head additions can never lose a timely or silence a negative.
  for(const [tag,v] of Object.entries(alarms)){
    const old=alarms[tag.includes('~')?tag.split('~')[0]+'~trim':'trim'];
    if(old.related!==null)assert.ok(v.related!==null&&v.related<=old.related+1e-8);
    if(old.first!==null)assert.ok(v.first!==null&&v.first<=old.first+1e-8);
  }
  if(diagnostics)row.diagnostics=diagnostics;
  return row;
}

if(import.meta.main&&isMainThread)await launch();
else if(import.meta.main){
  const config=await study(workerData.name);
  worker((i,ctx)=>{
    const data=read(ctx.dir,i),ref=ctx.ref?read(ctx.ref,i):null;
    return data.map((a,j)=>a.scenes.map((_,s)=>{
      const x=compute(a,s,ctx,config);
      if(ref){
        const y=ref[j][s];
        for(const k of ['id','positive','hit','stop','group','family','seed'])assert.equal(x[k],y[k]);
        if(!config.changesInput){
          assert.deepEqual(x.views.run.alarms.trim,y.views.fastTrim.alarms['trim.centre']);
          assert.equal(x.points.trim,y.views.fastTrim.extra.trim);
        }
      }
      return x;
    }));
  });
}
