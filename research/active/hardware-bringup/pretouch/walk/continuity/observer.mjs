// Analysis only. The observer is told BOTH complete scenes and exact
// timing/trajectory. It scores the two original noisy histograms separately
// against expected returns. This is not an online detector or an upper bound.
import {join} from 'node:path';
import assert from 'node:assert/strict';
import {isMainThread} from 'node:worker_threads';
import {open,read,worker,execute,versions} from '../sweep/pool.mjs';
import {inertialTrack} from '../sweep/imu.mjs';
import {slotLag} from '../sweep/acquisition.mjs';
import {createOptical} from '../sweep/optical.mjs';
import {course} from '../filament/wires.mjs';
import {validate} from '../filament/shoot.mjs';
import {files} from '../filament/capture.mjs';
import {band} from '../filament/weak.mjs';
import {region,layouts} from '../filament/transport.mjs';

const trim=region(layouts.trim),sources=files.concat('../continuity/observer','../filament/transport');
const EPS=1e-8;
export function expected(a,j,opt,noisy=false){
  const scene=a.scenes[j],u=a.unit,profile=validate(opt);
  const track=course(scene),{cfg,boxes,poses}=track;
  const {pitch,gain,exposure,hz}=profile;
  const wear=inertialTrack(u.kind,u.wearSeed,u.offset+pitch-6);
  const stop=course(a.scenes[0]).stop;
  assert.ok(track.stop>=stop-EPS);
  const frames=[];
  const sense=createOptical({...cfg,...profile,power:cfg.power*gain,
    noise:noisy,seed:u.seed,ambient:u.ambient},boxes,counts=>frames.push(trim(band(counts))));
  function at(t,i){
    t=Math.max(0,t);
    while(i&&poses[i-1].t>t)i--;
    const b=poses[i],a=i?poses[i-1]:b,f=i?(t-a.t)/(b.t-a.t):1;
    const value=k=>b.t===t?b[k]:a[k]+f*(b[k]-a[k]);
    const {dx,dy,ds,pitch,yaw,roll}=wear.at(t);
    return {t,x:value('x')+dx,y:cfg.height-value('duck')-41+dy,s:value('s')+16+ds,pitch,yaw,roll};
  }
  for(let i=0;i<poses.length;i+=60/hz){
    const {t}=poses[i],samples=[];
    const arrival=Math.ceil((t+.066-EPS)*60)/60;
    if(arrival>stop-.8+EPS)break;
    assert.equal(t,a.records[j].frames[frames.length].raw.t);
    for(let slot=0;slot<4;slot++)for(const k of [5,3,1]){
      samples.push({...at(t-slotLag(slot,exposure)-exposure/1000*k/6,i),slot});
    }
    sense(at(t,i),frames.length,samples);
  }
  return frames;
}

export function contrast(a,b,x,y){
  let power=0,pos=0,neg=0;
  for(let k=0;k<a.length;k++){
    const mid=.5*(a[k]+b[k]),w=(a[k]-b[k])/Math.max(mid,1e-8);
    power+=w*(a[k]-b[k]);
    pos+=w*(x[k]-mid);
    neg+=w*(y[k]-mid);
  }
  return {power,pos,neg};
}
function inspect(a,opt){
  const plus=expected(a,0,opt),minus=expected(a,1,opt);
  assert.equal(plus.length,minus.length);
  const results=plus.map((p,i)=>contrast(p,minus[i],
    trim(a.records[0].frames[i].raw.band),trim(a.records[1].frames[i].raw.band)));
  const b=a.scenes[0];
  return {id:b.id,group:b.group,ambient:a.unit.ambient,speed:b.spec.cfg.speed,results};
}

export function summarize(items,limit){
  let ties=0,right=0,falseHits=0,both=0,weak=0;
  const separation=[];
  for(const {results} of items){
    let power=0,pos=0,neg=0;
    for(const z of results.slice(-limit)){power+=z.power;pos+=z.pos;neg+=z.neg}
    separation.push(Math.sqrt(power));
    if(!power)ties++;
    if(power<1)weak++;
    if(pos>0)right++;
    if(neg>0)falseHits++;
    if(pos>0&&neg<0)both++;
  }
  const n=items.length;
  separation.sort((a,b)=>a-b);
  return {n,right,falseHits,both,ties,weak,median:separation[Math.floor(n/2)]};
}
if(import.meta.main&&isMainThread){
  const [root,command='8']=process.argv.slice(2);
  const dir=join(root,'records','fresh'),dest=join(root,'observer');
  const {manifest,run}=open(dir),{size,opt}=manifest.meta;
  assert.equal(size,16);
  const blocks=Array.from({length:72},(_,i)=>i).filter(i=>i%2===Math.floor(i/18)%2)
    .concat(Array.from({length:36},(_,i)=>168+i));
  const meta={source:run.digest,opt,blocks};
  if(command==='report'){
    const data=open(dest);
    assert.deepEqual(data.manifest.meta,meta);
    assert.deepEqual(versions(['pool',...sources]),data.manifest.sources);
    const rows=blocks.flatMap((b,i)=>read(dest,i).map((x,j)=>{
      assert.equal(x.id,2*(b*size+j));return x;
    }));
    const groups={};
    for(const [g,items] of Map.groupBy(rows,x=>x.group)){
      assert.equal(items.length,576);
      groups[g]=Object.fromEntries([1,2,3,4,Infinity].map(n=>[n,summarize(items,n)]));
      groups[g].fast=summarize(items.filter(x=>x.speed>=135),Infinity);
    }
    console.log(JSON.stringify({digest:data.run.digest,groups}));
  }else{
    const jobs=Number(command);assert.ok(jobs<=9);
    await execute({url:import.meta.url,dir:dest,count:blocks.length,jobs,files:sources,meta,
      payload:{dir,opt},input:i=>blocks[i]});
  }
}else if(import.meta.main)worker((i,{dir,opt})=>read(dir,i).map(a=>inspect(a,opt)));
