import {join} from 'node:path';
import {isMainThread} from 'node:worker_threads';
import {isDeepStrictEqual as equal} from 'node:util';
import {open,read,worker,execute,versions} from '../sweep/pool.mjs';
import {receiver} from '../sweep/wearable.mjs';
import {expected} from '../sweep/choices.mjs';
import {files,loadModel} from './scores.mjs';
import {course} from './wires.mjs';
import {protect,trim} from './judge.mjs';
import {compare,summarize} from './report.mjs';
import {validate} from './shoot.mjs';
import {clocks,compactReader,layouts,keys,region} from './transport.mjs';
import {combine,groupedReader} from './grouped.mjs';

const sources=files.concat(['grouped','grouped-review','transport','report'].map(k=>'../filament/'+k));
const crop=region(layouts.trim),factors=[1,2,4,8];
const modes=['fastTrim','fastSmall','serialTrim'];
const channels=['trim',...factors.map(n=>'g'+n)];
const groups=[{key:'',variants:['D',...channels.map(c=>c+'.centre')]}];

function groupedFrames(profile,record){
  const trimRead=compactReader(profile,layouts.trim);
  const channels=factors.map(n=>({n,read:groupedReader(profile,n)}));
  const frames=[];
  for(let j=0;j<record.frames.length;j+=10/profile.hz){
    const {raw,measured}=record.frames[j],{t,depth,band,ambient}=raw;
    const focus={trim:trimRead({depth,t,ambient,counts:crop(band)})};
    for(const {n,read} of channels){
      const bins=combine(band,n);
      focus['g'+n]=read({depth,t,bins,background:ambient*n});
    }
    frames.push({raw:{t,depth,focus},measured});
  }
  return {frames,profile};
}

export function replayGroups(entry,i,{opt,model}){
  const scene=entry.scenes[i],record=entry.records[i],route=course(scene);
  const {cfg,poses,hit,stop,boxes}=route;
  const base=validate(opt),views={},cache={};
  if(base.hz!==10||base.mount!=='chest')throw Error('Use 10 Hz chest data');
  for(const m of modes){
    const [hz,delay]=clocks[m];
    const stream=cache[hz]??=groupedFrames({...base,hz},record);
    const {tick,cfg:calibration}=receiver({height:cfg.height,delay},stream.profile);
    const ticks=[],origins=new Map();
    let index=0;
    for(const pose of poses){
      const now=pose.t,frame=stream.frames[index];
      let packet=null;
      if(frame&&frame.raw.t+delay*.001<=now+1e-8){
        packet={t:frame.raw.t,depth:frame.raw.depth,...frame.measured};index++;
      }
      const {p,f,health}=tick(now,packet);
      if(health==='gap')throw Error('Clock gap');
      ticks.push({p,f});origins.set(now,[pose.x,-pose.duck,pose.s-p.s]);
    }
    const obs={scene,unit:{},ticks,calibration,origins,boxes,hit,stop};
    // Same hold cap (150 ms) for 5 and 6 Hz.
    const {alarms,points}=protect(obs,stream,model,Math.max(hz,6),channels,groups);
    views[m]={point:null,echo:null,alarms,extra:points};
  }
  return {...trim(entry),positive:scene.positive,hit:hit?.part??null,stop,views};
}

export function reviewGroups(root,key){
  const dir=join(root,'grouped',key),{run,manifest}=open(dir);
  const other=join(root,'transport',key),before=open(other);
  const source=open(join(root,'records',key));
  if(source.run.digest!==manifest.meta.source||source.run.digest!==before.manifest.meta.source||
    run.count!==before.run.count||source.run.count!==run.count||
    !equal(versions(['pool',...sources]),manifest.sources))throw Error('Mismatched replay source');
  const rows=[];let checks=0;
  for(let i=0;i<run.count;i++){
    const items=read(dir,i),old=read(other,i);
    if(items.length!==old.length)throw Error('Missing row');
    for(const [j,pair] of items.entries()){
      if(pair.length!==old[j].length)throw Error('Missing control');
      for(const [k,item] of pair.entries())for(const mode of modes){
        const ref=old[j][k],v=item.views[mode].alarms;
        if(item.id!==ref.id||item.positive!==ref.positive||
           !equal(v.D,ref.views[mode].alarms.D)||
           !equal(v['trim.centre'],ref.views[mode].alarms['trim.centre']))throw Error('Baseline drift');
        for(const a of Object.values(v)){
          const old=v.D;
          if(old.related!==null&&(a.related===null||a.related>old.related+1e-8)||
            old.first!==null&&(a.first===null||a.first>old.first+1e-8))
            throw Error('Extra evidence suppressed primary');
        }
        checks++;
      }
      rows.push(pair);
    }
  }
  if(checks!==modes.length*manifest.meta.trials)throw Error('Changed sample size');
  const targets=rows.filter(p=>['rod','wire'].includes(p[0].group));
  const pairs={};
  for(const [mode,merges] of [['fastTrim',[1,2,4,8]],['fastSmall',[4]],['serialTrim',[2,4]]]){
    for(const n of merges)pairs[mode+'/'+n]=compare(targets,mode+'/trim.centre',targets,mode+'/g'+n+'.centre');
  }
  return {key,digest:run.digest,checks,groups:summarize(rows),background:summarize(targets,'ambient'),pairs};
}

if(import.meta.main&&isMainThread){
  const [root,key,arg='8']=process.argv.slice(2);
  if(!keys.includes(key))throw Error('Unexpected dataset');
  if(arg==='report')console.log(JSON.stringify(reviewGroups(root,key)));
  else{
    const dir=join(root,'records',key),{manifest,run}=open(dir),{opt,trials}=manifest.meta;
    const model=loadModel(join(root,'..','sweep-20261230'));
    await execute({url:import.meta.url,dir:join(root,'grouped',key),count:run.count,
      jobs:Number(arg),payload:{dir,opt,model},files:sources,
      meta:{key,opt,trials,db:expected.db,factors,modes,clocks,source:run.digest}});
  }
}else if(import.meta.main)worker((j,ctx)=>
  read(ctx.dir,j).map(e=>e.scenes.map((_,i)=>replayGroups(e,i,ctx))));
