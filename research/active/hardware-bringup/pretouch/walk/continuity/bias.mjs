// Input sensitivity only. "under" and "over" change the reported scalar;
// "gradient" perturbs equivalent counts horizontally after acquisition.
import assert from 'node:assert/strict';
import {join} from 'node:path';
import {isMainThread} from 'node:worker_threads';
import {open,execute,worker,read,versions} from '../sweep/pool.mjs';
import {files,loadModel} from '../filament/scores.mjs';
import {summarize,compare} from '../filament/report.mjs';
import {sources as echo,selected} from './selected.mjs';
import {balance} from './background.mjs';
import {evaluate} from './evaluate.mjs';

const sources=files.concat('../filament/transport','../filament/report',
  ...['chain','evaluate','selected','background','bias',...echo].map(k=>'../continuity/'+k));

export function change(packet,kind,i){
  if(kind==='clean')return packet;
  const {counts,ambient}=packet;
  if(kind==='gradient'){
    return {ambient,counts:Float32Array.from(counts,(n,j)=>n*(1+.02*(Math.floor(j/32)%6-2.5)))};
  }
  if(kind==='switch')kind=(i>>2)%2?'under':'over';
  assert.ok(['under','over'].includes(kind));
  return {counts,ambient:ambient*(kind==='under'?.95:1.05)};
}

function record(a,j,ctx){
  let result;
  const alarms={};
  for(const setting of ctx.tests){
    const [kind,mode]=setting.split('-');
    const sample=evaluate(a,j,ctx,{three:selected()},undefined,
      (v,i)=>balance(change(v,kind,i),mode));
    result??=sample;
    for(const [name,x] of Object.entries(sample.views.run.alarms))alarms[setting+'-'+name]=x;
  }
  const {points,onset,views,...meta}=result;
  // Do not publish unrelated channels' point times or onsets.
  return {...meta,views:{run:{point:views.run.point,echo:views.run.echo,alarms}}};
}

function report(dest,meta){
  const {run,manifest}=open(dest);
  assert.deepEqual(manifest.meta,meta);
  assert.deepEqual(manifest.sources,versions(['pool',...sources]));
  const rows=[];
  for(const [i,b] of meta.blocks.entries()){
    const block=read(dest,i);
    assert.equal(block.length,meta.size);
    for(const [j,pair] of block.entries()){
      for(const x of pair)assert.equal(x.id,2*(meta.size*b+j));
      rows.push(pair);
    }
  }
  const output={},delta={};
  for(const [g,s] of Object.entries(summarize(rows))){
    const stats=output[g]={};
    for(const [k,v] of Object.entries(s)){
      const {timely,fp,lost,both,held,first,n}=v;
      stats[k.slice(4)]={n,timely,fp,lost,both,held,first};
    }
    if(g==='rod'&&meta.source==='calibration'){
      const subset=rows.filter(p=>p[0].group===g);
      for(const k of ['clean','under','over']){
        const {plus,minus,range}=compare(subset,'run/'+k+'-nominal-three',subset,'run/'+k+'-robust-three');
        delta[k]=Object.fromEntries(['timely','fp','lost'].map(m=>[m,[plus[m],minus[m],...range[m]]]));
      }
    }
  }
  return {digest:run.digest,groups:output,delta};
}

if(import.meta.main&&isMainThread){
  const [old,out,source,command='8']=process.argv.slice(2);
  assert.ok(['dev','calibration'].includes(source));
  const dev=source==='dev',dir=dev?join(old,'records','main-all-far.arc.tile'):join(out,'records',source);
  const dest=join(out,source,'bias'),{manifest,run}=open(dir),{size,opt}=manifest.meta;
  const blocks=dev?Array.from({length:96},(_,i)=>i<72?i:i+108):
    Array.from({length:run.count},(_,i)=>i);
  const kinds=dev?['clean','under','over']:['clean','under','over','switch','gradient'];
  const modes=dev?['nominal','robust','guard','floor']:['nominal','robust'];
  const tests=kinds.flatMap(k=>modes.map(m=>k+'-'+m));
  const meta={input:run.digest,source,size,opt,blocks,tests};
  if(command==='report')console.log(JSON.stringify(report(dest,meta)));
  else{
    const jobs=Number(command);
    assert.ok(jobs<=9);
    const model=loadModel(join(out,'..','sweep-20261230'));
    await execute({url:import.meta.url,dir:dest,meta,files:sources,jobs,count:blocks.length,
      input:i=>blocks[i],payload:{model,opt,dir,tests}});
  }
}else if(import.meta.main)worker((b,ctx)=>read(ctx.dir,b).map(a=>a.scenes.map((_,j)=>record(a,j,ctx))));
