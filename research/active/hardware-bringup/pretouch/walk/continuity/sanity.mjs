// Counterfactuals on the same thin-rod geometry. Never remove or add a
// surface in the online code. A ghost match is counted as an error.
import assert from 'node:assert/strict';
import {join} from 'node:path';
import {isMainThread} from 'node:worker_threads';
import {open,read,execute,worker,versions} from '../sweep/pool.mjs';
import {files,loadModel} from '../filament/scores.mjs';
import {shoot} from '../filament/shoot.mjs';
import {evaluate} from './evaluate.mjs';
import {selected,sources as echo} from './selected.mjs';

const sources=files.concat('../filament/transport',
  ...['sanity','chain','evaluate','selected',...echo].map(k=>'../continuity/'+k));
function stats(row){
  return Object.fromEntries(Object.entries(row.views.run.alarms).map(([k,v])=>[k,{
    any:v.first!==null,early:v.first!==null&&v.first<=row.stop-.8+1e-8,
    target:v.outcome==='timely',related:v.related!==null
  }]));
}
function test(a,ctx,ref){
  const channels={three:selected()};
  const pos=a.scenes[0],absent=structuredClone(pos);
  assert.ok(['rod','cross'].includes(pos.group));
  absent.positive=false;
  absent.spec.scene=absent.spec.scene.filter(b=>b.id!=='target');
  const empty=shoot(absent,a.unit,ctx.opt);
  // For the negative control retain original path cutoff and judge volume
  // but generate no returns from the missing object. Same sensor seed.
  const ghost=evaluate({...a,records:[empty]},0,ctx,channels);
  const rows={};
  for(const [k,scale] of [['nominal',1],['under',.95],['over',1.05]]){
    const change=({counts,ambient})=>({counts,ambient:ambient*scale});
    rows[k]=[0,1].map(j=>{
      const row=evaluate(a,j,ctx,channels,undefined,change);
      if(scale===1){
        assert.equal(row.id,ref[j].id);
        for(const tag of ['trim','three'])assert.deepEqual(row.views.run.alarms[tag],ref[j].views.run.alarms[tag]);
      }
      return stats(row);
    });
  }
  return {id:ghost.id,group:pos.group,ambient:a.unit.ambient,family:pos.family,ghost:stats(ghost),rows};
}

function collect(items){
  const n=items.length,ghost={},scale={};
  for(const name of ['trim','three']){
    const count=f=>items.filter(f).length;
    ghost[name]=Object.fromEntries(['any','early','target','related'].map(k=>[k,count(x=>x.ghost[name][k])]));
    for(const k of ['nominal','under','over']){
      const b=scale[k]??={};
      b[name]={timely:count(x=>x.rows[k][0][name].target),fp:count(x=>x.rows[k][1][name].any),
        lost:count(x=>!x.rows[k][0][name].related)};
    }
  }
  const gained=items.filter(({rows:{nominal:[v]}})=>v.three.target&&!v.trim.target);
  return {n,scale,ghost,gained:gained.length,alsoGhost:gained.filter(v=>v.ghost.three.target).length};
}

if(import.meta.main&&isMainThread){
  const [out,command='8']=process.argv.slice(2),dir=join(out,'records','fresh');
  const nominal=join(out,'fresh','selected'),dest=join(out,'sanity');
  const {manifest,run}=open(dir),ref=open(nominal),{opt,size}=manifest.meta;
  assert.equal(ref.manifest.meta.input,run.digest);
  const blocks=Array.from({length:1728/size},(_,i)=>i<1152/size?i:i+1536/size);
  const count=blocks.length;
  const meta={opt,size,source:run.digest,nominal:ref.run.digest,count,blocks};
  if(command==='report'){
    const data=open(dest);
    assert.deepEqual(meta,data.manifest.meta);
    assert.deepEqual(versions(['pool',...sources]),data.manifest.sources);
    const rows=Array.from({length:count},(_,i)=>read(dest,i)).flat();
    assert.equal(rows.length,1728);
    const by=k=>Object.fromEntries(Array.from(Map.groupBy(rows,x=>x[k]),([key,v])=>[key,collect(v)]));
    console.log(JSON.stringify({digest:data.run.digest,groups:by('group'),family:by('family'),ambient:by('ambient')}));
  }else{
    const jobs=Number(command),model=loadModel(join(out,'..','sweep-20261230'));
    assert.ok(jobs<=9);
    await execute({url:import.meta.url,dir:dest,count,jobs,files:sources,
      input:i=>blocks[i],payload:{dir,nominal,opt,model},meta});
  }
}else if(import.meta.main)worker((i,ctx)=>{
  const ref=read(ctx.nominal,i);
  return read(ctx.dir,i).map((a,j)=>test(a,ctx,ref[j]));
});
