// Same synthetic recording and latency. Fixed subwindows only, never
// selected from the target, speed, measured range or future observation.
import assert from 'node:assert/strict';
import {join} from 'node:path';
import {isMainThread} from 'node:worker_threads';
import {open,read,execute,worker,versions} from '../sweep/pool.mjs';
import {expected} from '../sweep/choices.mjs';
import {files,loadModel} from './scores.mjs';
import {validate} from './shoot.mjs';
import {playback,protect,trim} from './judge.mjs';
import {layouts,compactReader,region,costs} from './transport.mjs';
import {summarize,compare} from './report.mjs';

const key='main-all-far.arc.tile',delay=66;
const sources=files.concat(['transport','report','range-budget'].map(k=>'../filament/'+k));
export const windows={
  trim:layouts.trim,
  farther:{...layouts.trim,lo:22},
  middle:{...layouts.mini,bins:46,lo:15},
  twoRows:{...layouts.low,bins:46,lo:15}
};
const methods=Object.keys(windows);
const variants=methods.map(k=>k+'.centre');
const bytes=Object.fromEntries(methods.map(k=>[k,costs(windows[k]).bytes]));
assert.ok(methods.every(k=>bytes[k]<=bytes.trim));

function replay(entry,i,{opt,model}){
  const scene=entry.scenes[i],record=entry.records[i],profile=validate(opt);
  const obs=playback(scene,record,opt,{delay});
  const channels=Object.entries(windows).map(([k,v])=>[k,region(v),compactReader(profile,v)]);
  const frames=record.frames.map(({raw,measured})=>{
    const {t,band,ambient,depth}=raw,focus={};
    for(const [k,cut,process] of channels)
      focus[k]=process({t,ambient,depth,counts:cut(band)});
    return {raw:{t,depth,focus},measured};
  });
  const {alarms,points}=protect(obs,{frames},model,profile.hz,methods,[{key:'',variants}]);
  const {hit,stop,point,echo}=obs;
  return {...trim(entry),positive:scene.positive,hit:hit?.part??null,stop,
    views:{fixed:{alarms,point,echo,extra:points}}};
}
function config(root){
  const dir=join(root,'records',key),ref=join(root,'transport',key);
  const {manifest,run}=open(dir),base=open(ref);
  const {opt,n}=manifest.meta,m=base.manifest.meta;
  assert.deepEqual([opt.pitch,opt.hz,opt.exposure,opt.weak],[10,10,22,'tile']);
  assert.deepEqual(m.opt,opt);
  assert.equal(m.source,run.digest);
  assert.deepEqual(m.layouts.trim,windows.trim);
  assert.deepEqual(m.clocks.fastTrim,[10,delay]);
  assert.equal(m.key,key);
  assert.equal(run.count,base.run.count);
  assert.equal(n,3264);
  const meta={source:run.digest,reference:base.run.digest,db:expected.db,windows,bytes,delay,opt,n};
  return {dir,ref,count:run.count,meta};
}

function check(root,out){
  const {ref,count,meta}=config(root),{manifest,run}=open(out);
  assert.deepEqual(manifest.meta,meta);
  assert.deepEqual(manifest.sources,versions(['pool',...sources]));
  assert.equal(count,run.count);
  const rows=[];
  for(let i=0;i<count;i++){
    const data=read(out,i),base=read(ref,i);
    assert.equal(data.length,base.length);
    for(const [j,pair] of data.entries()){
      assert.equal(pair.length,base[j].length);
      for(const [s,x] of pair.entries()){
        const y=base[j][s],ref=y.views.fastTrim,a=x.views.fixed;
        for(const k of ['id','positive','stop','hit','seed','group','family','speed'])
          assert.equal(x[k],y[k]);
        assert.deepEqual(a.alarms['trim.centre'],ref.alarms['trim.centre']);
        assert.deepEqual(a.extra.trim,ref.extra.trim);
      }
      rows.push(pair);
    }
  }
  assert.equal(rows.length,meta.n);
  assert.equal(new Set(rows.map(p=>p[0].id)).size,rows.length);
  const summaries=summarize(rows),groups={};
  for(const [g,scores] of Object.entries(summaries)){
    const pairs=rows.filter(p=>p[0].group===g),result=groups[g]={};
    for(const k of methods){
      const name='fixed/'+k+'.centre';
      const {n,timely,fp,lost,both,lead1}=scores[name];
      const points=pairs.filter(([x])=>{
        const v=x.views.fixed;
        return x.positive&&[v.point,v.extra[k]].some(t=>t!==null&&t<=x.stop-.8+1e-8);
      }).length;
      const delta={};
      if(k!=='trim'){
        const {plus,minus,range}=compare(pairs,'fixed/trim.centre',pairs,name);
        for(const m of ['timely','fp','lost','both'])delta[m]=[plus[m],minus[m],...range[m]];
      }
      result[k]={n,points,timely,fp,lost,both,lead1,delta};
    }
  }
  const rods=rows.filter(p=>p[0].group==='rod');
  const speeds=summarize(rods.map(p=>p.map(x=>({...x,band:x.speed<100?'slow':x.speed<135?'mid':'fast'}))),'band');
  return {digest:run.digest,meta,groups,speeds};
}

if(import.meta.main&&isMainThread){
  const [root,dest,command='9']=process.argv.slice(2),out=join(dest,'range');
  if(command==='report')console.log(JSON.stringify(check(root,out)));
  else{
    const {dir,count,meta}=config(root);
    const model=loadModel(join(root,'..','sweep-20261230'));
    await execute({url:import.meta.url,dir:out,count,jobs:Number(command),meta,files:sources,
      payload:{dir,model,opt:meta.opt}});
  }
}else if(import.meta.main)worker((i,ctx)=>
  read(ctx.dir,i).map(a=>a.scenes.map((_,j)=>replay(a,j,ctx))));
