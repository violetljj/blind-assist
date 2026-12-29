// Engineering comparison on previously seen trajectories. Source is
// 10 Hz, 22 ms per group. Keep alternate frames and only five complete
// 8:1 groups. This is NOT a replay of hardware measurements.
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
import {gait} from './gait.mjs';
import {pixelMarker} from './pixels-camera.mjs';
import {layout,sumEight,coarseReader} from './coarse.mjs';
import {compactReader,keys,region} from './transport.mjs';

const fine={x:0,y:1,width:8,height:3,lo:16,bins:40};
const sources=files.concat(['coarse','coarse-review','transport','report'].map(k=>'../filament/'+k));
const sample=region(fine);
const delay=100;
const modes=['even','odd'];
const channels=['mid','fit','narrow','broad','fine'];
const variants=['D',...channels.map(c=>c+'.centre')];

function play(record,scene,route,profile,groups,model,offset){
  const {cfg,poses,hit,stop,boxes}=route;
  const finePeak=compactReader(profile,fine);
  const {tick,cfg:calibration}=receiver({height:cfg.height,delay},profile);
  const shape=coarseReader(profile),a=coarseReader(profile,.25),b=coarseReader(profile,.55);
  const ticks=[],origins=new Map(),frames=[];
  let i=offset;
  for(const truth of poses){
    const current=record.frames[i],now=truth.t;
    let packet=null;
    if(current&&current.raw.t+delay*.001<=now+1e-8){
      const {t,depth,band,ambient}=current.raw;
      packet={t,depth,...current.measured};
      const input={depth,bins:sumEight(band),background:layout.merge*ambient};
      const focus={...shape(input),narrow:a(input).fit,broad:b(input).fit,
        fine:finePeak({depth,t,counts:sample(band),ambient})};
      frames.push({raw:{depth,t,focus}});i+=2;
    }
    const {p,f,health}=tick(now,packet);
    if(health==='gap')throw Error('Unexpected clock gap');
    ticks.push({p,f});origins.set(now,[truth.x,-truth.duck,truth.s-p.s]);
  }
  const obs={scene,unit:{},ticks,calibration,origins,boxes,hit,stop};
  // As in transport.mjs, protect uses the frequency ONLY for the
  // hold cap. The cap at 5 Hz and 6 Hz is identical (150 ms).
  const {alarms,points}=protect(obs,{frames},model,6,channels,groups);
  return {echo:null,point:null,alarms,extra:points};
}

export function replay(entry,index,{model,opt,camera}){
  const current=entry.records[index],scene=entry.scenes[index],route=course(scene);
  const profile={...validate(opt),hz:5},views={};
  if(opt.hz!==10||profile.mount!=='chest')throw Error('Expected a 10 Hz chest recording');
  const groups=[{key:'',variants}];
  if(camera&&scene.group==='edge'){
    const u=entry.unit,unit={...u,offset:u.offset+profile.pitch-6};
    const poses=gait(route.poses,u.moveSeed,u.gait);
    const cm=pixelMarker(poses,u.auxSeed,{name:'normal',light:'room',unit}).map(x=>x.cm);
    groups.push({key:'room',cm,variants:['D','fit.centre','fine.centre']});
  }
  modes.forEach((label,offset)=>{
    views[label]=play(current,scene,route,profile,groups,model,offset);
  });
  return {...trim(entry),positive:scene.positive,hit:route.hit?.part??null,stop:route.stop,views};
}

export function review(root,key){
  const dir=join(root,'coarse',key),{run,manifest}=open(dir);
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
           !equal(v.D,ref.views[mode].alarms.D))throw Error('Baseline drift');
        for(const [name,a] of Object.entries(v)){
          const old=name.startsWith('room')?v.room:v.D;
          if(old.related!==null&&(a.related===null||a.related>old.related+1e-8)||
            old.first!==null&&(a.first===null||a.first>old.first+1e-8))
            throw Error('Extra evidence suppressed primary');
        }
        checks++;
      }
      rows.push(pair);
    }
  }
  if(checks!==2*manifest.meta.trials)throw Error('Changed sample size');
  const groups=summarize(rows);
  const comparisons={};
  for(const [group,pairs] of Map.groupBy(rows,r=>r[0].group)){
    if(group==='quiet')continue;
    comparisons[group]={};
    for(const mode of modes)comparisons[group][mode]=compare(pairs,mode+'/D',pairs,mode+'/fit.centre');
  }
  const positives=rows.filter(p=>['rod','wire'].includes(p[0].group));
  return {key,digest:run.digest,checks,groups,comparisons,background:summarize(positives,'ambient')};
}

if(import.meta.main&&isMainThread){
  const [root,key,arg='8']=process.argv.slice(2);
  if(!keys.includes(key))throw Error('Unexpected dataset');
  if(arg==='report')console.log(JSON.stringify(review(root,key)));
  else{
    const dir=join(root,'records',key),{manifest,run}=open(dir),{opt,trials}=manifest.meta;
    const camera=key===keys[0],model=loadModel(join(root,'..','sweep-20261230'));
    await execute({url:import.meta.url,dir:join(root,'coarse',key),count:run.count,
      jobs:Number(arg),payload:{dir,opt,model,camera},files:sources,
      meta:{key,opt,camera,trials,db:expected.db,layout,fine,delay,source:run.digest}});
  }
}else if(import.meta.main)worker((j,ctx)=>
  read(ctx.dir,j).map(e=>e.scenes.map((_,i)=>replay(e,i,ctx))));
