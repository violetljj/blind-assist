import {join} from 'node:path';
import {isMainThread} from 'node:worker_threads';
import {isDeepStrictEqual as equal} from 'node:util';
import {open,read,execute,worker,versions} from '../sweep/pool.mjs';
import {expected} from '../sweep/choices.mjs';
import {worldPolicies} from '../sweep/blind-body.mjs';
import {score} from '../occupancy/harness.mjs';
import {course,assignWire} from './wires.mjs';
import {playback,trim} from './judge.mjs';
import {validate} from './shoot.mjs';
import {files,loadModel} from './scores.mjs';
import {gait} from './gait.mjs';
import {pixelMarker} from './pixels-camera.mjs';
import {keys,region,layouts} from './transport.mjs';
import {alternatives,guards} from './measured.mjs';
import {columns,compare,summarize} from './report.mjs';
import {episode} from './onset.mjs';

const sources=files.concat(['transport','measured','measured-review','report','onset'].map(k=>'../filament/'+k));
const methods=guards.flatMap(k=>[k,k+'Plus']);

function view(scene,record,opt,model,small,poses){
  const layout=small?'trim':'wide',crop=region(layouts[layout]);
  const obs=playback(scene,record,opt,{delay:small?66:33});
  const evaluate=alternatives(obs.calibration,validate(opt),model,layout);
  // Construct one causal decision per tick. Only the independent scorer
  // below sees the physical translation, stop or target assignment.
  let pos=0;
  const verdicts=[],log={},rules={};
  const ticks=obs.ticks.map(({p,f},j)=>{
    let packet=null;
    if(f){
      const {raw}=record.frames[pos++];
      if(raw.t!==f.t)throw Error('Mismatched packet');
      packet={counts:crop(raw.band),ambient:raw.ambient};
    }
    const {answers,hits}=evaluate(p,f,packet,poses?poses[j].cm:0);
    verdicts.push(answers);
    return {p,f:f&&{t:f.t,points:f.points.concat(hits.map(x=>x.source))}};
  });
  for(const method of methods){
    log[method]=[];
    rules[method]=()=>{
      let i=0;
      return p=>{
        if(p.t!==ticks[i].p.t)throw Error('Clock mismatch');
        return verdicts[i++][method];
      };
    };
  }
  const records=score({...obs,ticks},worldPolicies(obs,rules),(k,e)=>log[k].push(e),
    scene.group==='wire'?assignWire:undefined);
  const alarms={},strict={};
  for(const v of records){
    const {name,first,firstId,related,part,seconds,bursts,held,outcome,lead}=v;
    alarms[name]={first,firstId,related,part,seconds,bursts,held,outcome,lead};
    const q=episode(log[name],obs.stop,scene.positive);
    if(q.first!==first||q.related!==related||q.held!==held)throw Error('Episode disagreement');
    strict[name]=+q.strictFirst;
  }
  return {alarms,strict,echo:null,point:null};
}

export function checkSupport(entry,i,{model,opt,camera}){
  const scene=entry.scenes[i],record=entry.records[i],route=course(scene);
  const views={};
  for(const small of [false,true])views[small?'trim':'wide']=view(scene,record,opt,model,small,null);
  if(camera&&scene.group==='edge'){
    const u=entry.unit,unit={...u,offset:u.offset+opt.pitch-6};
    const poses=gait(route.poses,u.moveSeed,u.gait);
    const room=pixelMarker(poses,u.auxSeed,{name:'normal',unit,light:'room'});
    views.room=view(scene,record,opt,model,true,room);
  }
  return {...trim(entry),positive:scene.positive,hit:route.hit?.part??null,stop:route.stop,views};
}

export function auditSupport(root,key){
  const dir=join(root,'measured',key),{manifest,run}=open(dir);
  const previous=join(root,'transport',key),old=open(previous);
  const record=open(join(root,'records',key));
  if(record.run.digest!==manifest.meta.source||record.run.digest!==old.manifest.meta.source||
    run.count!==old.run.count||record.run.count!==run.count||
    !equal(versions(['pool',...sources]),manifest.sources))throw Error('Incompatible anchors');
  const rows=[],camera=key===keys[0],vis=join(root,'dropouts');
  const begin=camera?open(vis).manifest.meta.first:-1;
  let checks=0;
  for(let i=0;i<run.count;i++){
    const items=read(dir,i),before=read(previous,i);
    if(items.length!==before.length)throw Error('Missing row');
    const room=items[0][0].views.room?read(vis,i-begin):null;
    for(const [j,pair] of items.entries()){
      if(pair.length!==before[j].length)throw Error('Missing control');
      for(const [k,item] of pair.entries()){
        const ref=before[j][k];
        if(item.id!==ref.id||item.positive!==ref.positive)throw Error('Misaligned samples');
        for(const [name,b,primary,rescue] of [
          ['wide',ref.views.anchor,'D','wide.centre'],
          ['trim',ref.views.fastTrim,'D','trim.centre'],
          ...room?[['room',room[j][k].views.trim,'room','room~plus']]:[]]){
          const a=item.views[name];
          if(!equal(a.alarms.all,b.alarms[primary])||!equal(a.alarms.allPlus,b.alarms[rescue]))
            throw Error('Changed base decisions at '+name+' '+item.id);
          checks++;
        }
      }
      rows.push(pair);
    }
  }
  if(checks!==2*manifest.meta.trials+(camera?1152:0))throw Error('Wrong sample size');
  const result=summarize(rows),pairs={};
  for(const [name,group] of Map.groupBy(rows,p=>p[0].group)){
    for(const method of columns(group[0])){
      const [mode,id]=method.split('/');
      result[name][method].strict=group.reduce((s,p)=>s+p[0].views[mode].strict[id],0);
    }
    if(name==='quiet')continue;
    const out=pairs[name]={};
    for(const k of ['measured','head','inside','deep','crown']){
      for(const m of name==='edge'&&camera?['trim','room']:['trim']){
        out[m+'/'+k]=compare(group,m+'/allPlus',group,m+'/'+k+'Plus');
      }
    }
  }
  const rods=rows.filter(p=>p[0].group==='rod'||p[0].group==='wire');
  return {key,digest:run.digest,checks,groups:result,pairs,family:summarize(rods,'family')};
}

if(import.meta.main&&isMainThread){
  const [root,key,arg='8']=process.argv.slice(2);
  if(!keys.includes(key))throw Error('Unsupported recording');
  if(arg==='report')console.log(JSON.stringify(auditSupport(root,key)));
  else{
    const dir=join(root,'records',key),{manifest,run}=open(dir),{opt,trials}=manifest.meta;
    const camera=key===keys[0],model=loadModel(join(root,'..','sweep-20261230'));
    await execute({url:import.meta.url,dir:join(root,'measured',key),count:run.count,
      jobs:Number(arg),payload:{dir,opt,model,camera},files:sources,
      meta:{key,opt,camera,trials,db:expected.db,guards,source:run.digest}});
  }
}else if(import.meta.main)worker((j,ctx)=>
  read(ctx.dir,j).map(e=>e.scenes.map((_,i)=>checkSupport(e,i,ctx))));
