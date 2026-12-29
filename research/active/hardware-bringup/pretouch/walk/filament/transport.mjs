// Engineering follow-up on already observed trajectories. No new optical
// samples, no emitter changes, no real I/O. This does not run old H3 on
// fictitious fine information. Only the ordinary distance path is directly
// format-compatible with a 64 x 16, 8:1 CNH readout.
import {isMainThread} from 'node:worker_threads';
import {join} from 'node:path';
import {receiver} from '../sweep/wearable.mjs';
import {execute,worker,read,open} from '../sweep/pool.mjs';
import {expected} from '../sweep/choices.mjs';
import {course} from './wires.mjs';
import {validate} from './shoot.mjs';
import {bandReader,compactSize,weakWindow} from './weak.mjs';
import {protect,trim} from './judge.mjs';
import {files,loadModel} from './scores.mjs';
import {summarize} from './report.mjs';

const EPS=1e-8;
export const layouts={
  wide:{x:0,y:1,width:8,height:3,lo:15,bins:46},
  trim:{x:1,y:1,width:6,height:3,lo:16,bins:32},
  mini:{x:2,y:1,width:4,height:3,lo:16,bins:32},
  low:{x:1,y:2,width:6,height:2,lo:16,bins:32}
};
export const clocks={
  anchor:[10,33],buffered:[10,100],odd:[5,100,1],even:[5,100,0],late:[5,133],
  fastSmall:[10,50],fastTrim:[10,66],serialSmall:[5,50],serialTrim:[5,66]
};
export const keys=['main-all-far.arc.tile','main-all-near.arc.tile','main-wire-far.audit.tile'];
export function costs({width,height,bins}){
  const n=width*height,v=n*bins,up=x=>4*Math.ceil(x/4);
  const bytes=28+4*v+up(v)+4*n+up(n);
  return {bytes,payloadMs:bytes*.009,withRangeMs:(bytes+1448)*.009,
    scaledMs:(bytes+1448)*95.2/6916};
}
function indices({x,y,width,height,lo,bins}){
  const v=[];
  if(![x,y,width,height,lo,bins].every(Number.isInteger)||x<0||x+width>8||
     y<1||y+height>4||lo<15||lo+bins>61||width<1||height<1||bins<9)throw Error('Outside source');
  for(let row=y;row<y+height;row++)for(let col=x;col<x+width;col++)
    for(let k=lo;k<lo+bins;k++)v.push(((row-1)*8+col)*(weakWindow.hi-weakWindow.lo)+k-weakWindow.lo);
  return v;
}

// Extract from a stored simulation record. The live reader only gets the
// compact result. Never consult an omitted location, even to nominate a peak.
export function region(layout){
  const addresses=indices(layout);
  return full=>{
    if(full?.length!==compactSize)throw Error('Expected a recorded band');
    return Float32Array.from(addresses,i=>full[i]);
  };
}
export function compactReader(timing,layout,star=false){
  const where=indices(layout),scratch=new Float32Array(compactSize),update=bandReader(timing,star);
  return ({depth,t,counts,ambient})=>{
    if(counts?.length!==where.length)throw Error('Wrong region');
    // Omitted pixels and delay bins remain zero. This can attenuate
    // boundary peaks but never provides evidence for another sample.
    for(let i=0;i<where.length;i++)scratch[where[i]]=counts[i];
    return update({depth,t,counts:scratch,ambient});
  };
}

function cropSeries(record,profile,offset){
  const channels=Object.entries(layouts).map(([id,layout])=>({
    id,take:region(layout),process:compactReader(profile,layout),
    extra:id==='mini'||id==='wide'?compactReader(profile,layout,true):null
  }));
  const frames=[];
  for(let j=offset;j<record.frames.length;j+=10/profile.hz){
    const {raw,measured}=record.frames[j];
    const {depth,t,ambient,band}=raw,focus={};
    for(const channel of channels){
      const input={depth,t,ambient,counts:channel.take(band)};
      focus[channel.id]=channel.process(input);
      if(channel.extra)focus[channel.id+'Star']=channel.extra(input);
    }
    frames.push({raw:{depth,t,focus},measured});
  }
  return {frames};
}

function runClock(route,stream,mode,profile,model,delay,source){
  const {cfg,hit,stop,poses,boxes}=route;
  const {tick,cfg:calibration}=receiver({height:cfg.height,delay},profile);
  const ticks=[],origins=new Map();
  let cursor=0;
  for(const truth of poses){
    const now=truth.t,frame=stream.frames[cursor];
    let input=null;
    if(frame&&frame.raw.t+delay*.001<=now+EPS){
      const {t,depth}=frame.raw;
      input={t,depth,...frame.measured};
      cursor++;
    }
    const {p,f,health}=tick(now,input);
    if(health==='gap')throw Error('Clock gap '+mode+' '+now);
    ticks.push({p,f});origins.set(now,[truth.x,-truth.duck,truth.s-p.s]);
  }
  const obs={scene:source,unit:{},ticks,calibration,origins,boxes,hit,stop};
  const channels=Object.keys(stream.frames[0].raw.focus);
  const groups=[{key:'',variants:['D',...channels.map(c=>c+'.centre')]}];
  // Only supplement's hold duration consumes this argument. Its cap is
  // already 150 ms at 6 Hz, i.e. min(150,1000/5) = min(150,1000/6).
  // The receiver above and actual frame selection both run at 5 Hz.
  const {alarms,points}=protect(obs,stream,model,Math.max(6,profile.hz),channels,groups);
  return {point:null,echo:null,alarms,extra:points};
}

export function post(entry,i,opt,model){
  const record=entry.records[i],scene=entry.scenes[i],route=course(scene),cache=new Map();
  const views={},timing=validate(opt);
  if(timing.hz!==10||timing.mount!=='chest'||timing.weak!=='tile')
    throw Error('Expected the 10 Hz chest readout');
  for(const [mode,[hz,delay,offset=0]] of Object.entries(clocks)){
    const profile={...timing,hz},key=hz+'/'+offset;
    if(!cache.has(key))cache.set(key,cropSeries(record,profile,offset));
    views[mode]=runClock(route,cache.get(key),mode,profile,model,delay,scene);
  }
  return {...trim(entry),positive:scene.positive,hit:route.hit?.part??null,stop:route.stop,views};
}

export function transport(root,key,verify=true){
  const dir=join(root,'transport',key),{run,manifest}=open(dir,verify);
  const records=open(join(root,'records',key),false);
  if(manifest.meta.source!==records.run.digest||run.count!==records.run.count)
    throw Error('Source changed');
  const pairs=[];
  const anchors=join(root,'scores',key,'port');
  for(let i=0;i<run.count;i++){
    const group=read(dir,i),port=read(anchors,i);
    if(group.length!==port.length)throw Error('Missing pairs');
    for(const [j,pair] of group.entries()){
      for(const [idx,item] of pair.entries()){
        const first=port[j][idx];
        if(item.id!==first.id||item.positive!==first.positive)throw Error('Bad row order');
        for(const [channel,old] of [['D','D'],['wide.centre','window.centre'],['wideStar.centre','star.centre']]){
          if(JSON.stringify(first.views.main.alarms[old])!==JSON.stringify(item.views.anchor.alarms[channel]))
            throw Error('Changed primary replay');
        }
      }
      pairs.push(pair);
    }
  }
  return {digest:run.digest,meta:manifest.meta,rows:pairs};
}
if(import.meta.main&&isMainThread){
  const [root,key,n='8']=process.argv.slice(2);
  if(!keys.includes(key))throw Error('Unsupported source');
  if(n==='report'){
    const {rows,digest}=transport(root,key);
    console.log(JSON.stringify({digest,groups:summarize(rows)}));
  }else{
    const dir=join(root,'records',key),{manifest,run}=open(dir),{opt,trials}=manifest.meta;
    const model=loadModel(join(root,'..','sweep-20261230'));
    await execute({url:import.meta.url,dir:join(root,'transport',key),count:run.count,
      jobs:Number(n),payload:{dir,opt,model},files:files.concat('../filament/transport','../filament/report'),
      meta:{key,opt,trials,db:expected.db,layouts,clocks,source:run.digest}});
  }
}else if(import.meta.main)worker((j,{dir,opt,model})=>
  read(dir,j).map(e=>e.scenes.map((_,i)=>post(e,i,opt,model))));
