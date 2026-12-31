// Factorial counterfactual: locked, upward-camera only, ToF only, common.
// Optical observations are recomputed for each new ToF translation.
import assert from 'node:assert/strict';
import {join} from 'node:path';
import {isMainThread} from 'node:worker_threads';
import {open,execute,worker,read,versions} from '../sweep/pool.mjs';
import {files,loadModel} from '../filament/scores.mjs';
import {playback,protect,trim} from '../filament/judge.mjs';
import {validate} from '../filament/shoot.mjs';
import {region,compactReader,layouts} from '../filament/transport.mjs';
import {bodyMotion} from './head.mjs';
import {silhouette} from './silhouette.mjs';
import {onRail} from './rail.mjs';
import {paired} from './results.mjs';
import {summarize} from '../filament/report.mjs';

const sources=files.concat('../filament/bridge','../filament/transport','../filament/report',
  ...['head','rail','mount','silhouette','silhouette-reader','silhouette-camera','results']
    .map(k=>'../continuity/'+k));
const cut=region(layouts.trim);
function judge(scene,record,heads,{opt,model}){
  const obs=playback(scene,record,opt,{delay:66});
  if(record.offset){
    // Original attribution assumed rigid alignment. Undo the constantly
    // varying extra translation only here, never pass it to a policy.
    for(const [t,xyz] of obs.origins){
      const delta=record.offset(t);
      obs.origins.set(t,xyz.map((v,k)=>v+delta[k]));
    }
  }
  const profile=validate(opt),compact=compactReader(profile,layouts.trim);
  const frames=record.frames.map(({raw,measured})=>{
    const {depth,ambient,t,band}=raw;
    return {measured,raw:{depth,t,focus:{trim:compact({depth,t,ambient,counts:cut(band)})}}};
  });
  const groups=Object.entries(heads).map(([key,cm])=>({key,cm,variants:['trim.centre']}));
  const {alarms}=protect(obs,{frames},model,profile.hz,['trim'],groups);
  const scores=Object.fromEntries(Object.entries(alarms).map(([k,v])=>[k.split('~')[0],v]));
  return {scores,stop:obs.stop,hit:obs.hit?.part??null};
}
function replay(a,s,ctx){
  const scene=a.scenes[s],{poses,seed,unit}=bodyMotion(a,s,ctx);
  const camera=railX=>silhouette(poses,seed,{unit,railX}).cm;
  const stable=camera(0),left=camera(-2),right=camera(2);
  const {scores,stop,hit}=judge(scene,a.records[s],{locked:stable,camL:left,camR:right},ctx);
  for(const [d,cm,side] of [[-2,left,'L'],[2,right,'R']]){
    const shift=onRail(a,s,ctx.opt,d);
    const head={['tof'+side]:stable,['both'+side]:cm};
    Object.assign(scores,judge(scene,shift,head,ctx).scores);
  }
  return {...trim(a),stop,hit,positive:scene.positive,
    views:{run:{point:null,echo:null,alarms:scores}}};
}

function report(dest){
  const dir=join(dest,'rail'),prior=join(dest,'dev','contours');
  const {run,manifest}=open(dir);
  assert.deepEqual(versions(['pool',...sources]),manifest.sources);
  const original=open(prior);
  assert.equal(original.manifest.meta.input,manifest.meta.source);
  const pairs=[];
  for(let i=0;i<run.count;i++){
    const reference=read(prior,i);
    for(const [j,pair] of read(dir,i).entries()){
      for(const [s,v] of pair.entries()){
        const a=reference[j][s];
        assert.equal(a.id,v.id);assert.equal(a.stop,v.stop);
        for(const [name,key] of [['locked','outline'],['camL','left'],['camR','right']]){
          assert.deepEqual(v.views.run.alarms[name],a.views.run.alarms[key+'~trim']);
        }
      }
      pairs.push(pair);
    }
  }
  assert.equal(pairs.length,576);
  const compare={};
  for(const side of ['L','R'])for(const src of ['locked','cam'+side,'tof'+side])
    compare[src+'-both'+side]=paired(pairs,src,'both'+side);
  const rows={};
  for(const [key,m] of Object.entries(summarize(pairs).edge)){
    const {n,timely,fp,lost,both,first,held}=m;
    rows[key.slice(4)]={n,timely,fp,lost,both,first,held};
  }
  return {digest:run.digest,rows,compare};
}
if(import.meta.main&&isMainThread){
  const [old,out,command='8']=process.argv.slice(2);
  if(command==='report')console.log(JSON.stringify(report(out)));
  else{
    const dir=join(old,'records','main-all-far.arc.tile'),{manifest,run}=open(dir);
    const {size,opt}=manifest.meta,first=2304/size,count=576/size;
    assert.equal(size,16);
    const model=loadModel(join(old,'..','sweep-20261230'));
    const jobs=Number(command);
    assert.ok(jobs<=9);
    await execute({url:import.meta.url,dir:join(out,'rail'),count,jobs,
      payload:{dir,first,model,opt},files:sources,meta:{opt,source:run.digest,first,count}});
  }
}else if(import.meta.main)worker((i,ctx)=>read(ctx.dir,i+ctx.first)
  .map(a=>a.scenes.map((_,j)=>replay(a,j,ctx))));
