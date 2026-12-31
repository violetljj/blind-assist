// Rebuild the selected chain from unlabelled JSONL, then apply the old
// judge. Match the complete compact score, not just a binary warning.
import assert from 'node:assert/strict';
import {join} from 'node:path';
import {cpus} from 'node:os';
import {read,open} from '../sweep/pool.mjs';
import {worldPolicies} from '../sweep/blind-body.mjs';
import {score} from '../occupancy/harness.mjs';
import {playback} from '../filament/judge.mjs';
import {loadModel} from '../filament/scores.mjs';
import {packets,encode} from './example.mjs';
import {session} from './stream.mjs';
import {change} from './bias.mjs';

export function check(a,i,opt,head,ref,feed,samples,setting=null){
  const obs=playback(a.scenes[i],a.records[i],opt,{delay:66}),events=[];
  let n=0;
  for(const input of packets(a,i,opt,head,setting?'robust':'nominal')){
    if(setting&&input.tof){
      const {counts,ambient}=input.tof;
      Object.assign(input.tof,change({counts,ambient},setting,++n));
    }
    const row=JSON.parse(encode(input));
    const start=performance.now(),v=feed(row),time=performance.now()-start;
    if(v.ready)continue;
    const kind=row.camera?(row.tof?'both':'camera'):row.tof?'tof':'tick';
    if(samples)samples[kind].push(1000*time);
    assert.equal(v.t,obs.ticks[events.length].p.t);
    if(Math.max(v.base.left,v.base.right)>=.45)assert.equal(v.answer,v.base);
    events.push(v);
  }
  assert.equal(events.length,obs.ticks.length);
  // The original score checker needs a nonempty support list at every
  // capture used by an alarm. Add the actual weak support to its exposure.
  const index=new Map();
  const ticks=obs.ticks.map(({p,f})=>{
    if(!f)return {p,f};
    const frame={t:f.t,points:f.points.slice()};
    index.set(f.t,frame);
    return {p,f:frame};
  });
  for(const e of events)for(const v of [e.base,e.answer])if(v.source){
    assert.ok(index.has(v.captured)&&v.captured+.066<=e.t+1e-8);
    index.get(v.captured).points.push(v.source);
  }
  const policies=Object.fromEntries(['base','answer'].map(name=>[name,()=>{
    let j=0;
    return ()=>events[j++][name];
  }]));
  const alarms=score({...obs,ticks},worldPolicies(obs,policies));
  for(const r of alarms){
    const prefix=setting?setting+'-robust-':head==='none'?'':head+'~';
    const key=prefix+(r.name==='base'?'trim':'three');
    const saved=ref.views.run.alarms[key];
    for(const [k,x] of Object.entries(saved))assert.equal(r[k],x,[head,r.name,a.id,i,k].join('/'));
  }
  return events.length;
}
export function verify(out){
  const dir=join(out,'records','fresh'),ref=join(out,'fresh','together');
  const {manifest,run}=open(dir),other=open(ref);
  assert.equal(run.digest,other.manifest.meta.input);
  const samples={tof:[],camera:[],both:[],tick:[]},counts={};
  const feed=session(loadModel(join(out,'..','sweep-20261230')));
  let trials=0,ticks=0;
  for(let b=0;b<run.count;b++){
    // One pair per block. Rotate within each block to cover thicknesses,
    // signs, gaits, lighting and motion order.
    const j=(7*b+3)%manifest.meta.size;
    const a=read(dir,b)[j],prior=read(ref,b)[j];
    const group=a.scenes[0].group;
    for(const head of ['none','limited'])for(const i of a.scenes.keys()){
      ticks+=check(a,i,manifest.meta.opt,head,prior[i],feed,b>=8?samples:null);
      const tag=group+'/'+head;
      counts[tag]=(counts[tag]??0)+1;
      trials++;
    }
  }
  const timings={};
  for(const [name,x] of Object.entries(samples)){
    x.sort((a,b)=>a-b);
    timings[name]={n:x.length,us:[.5,.95,.99].map(q=>x[Math.floor(q*(x.length-1))])};
  }
  return {cpu:cpus()[0].model,node:process.version,trials,ticks,counts,timings};
}
export function verifyRobust(out){
  const dir=join(out,'records','calibration'),ref=join(out,'calibration','bias');
  const {manifest,run}=open(dir),other=open(ref);
  assert.equal(run.digest,other.manifest.meta.input);
  const feed=session(loadModel(join(out,'..','sweep-20261230')));
  const counts={};
  let trials=0,ticks=0;
  for(const [b,i] of other.manifest.meta.blocks.entries()){
    const j=(7*b+3)%manifest.meta.size,a=read(dir,i)[j],prior=read(ref,b)[j];
    for(const kind of ['clean','under','over','switch','gradient'])for(const s of a.scenes.keys()){
      ticks+=check(a,s,manifest.meta.opt,'none',prior[s],feed,null,kind);
      const tag=a.scenes[s].group+'/'+kind;
      counts[tag]=(counts[tag]??0)+1;
      trials++;
    }
  }
  return {trials,ticks,counts};
}
if(import.meta.main){
  const [out,mode='nominal']=process.argv.slice(2);
  assert.ok(['nominal','robust'].includes(mode));
  console.log(JSON.stringify(mode==='nominal'?verify(out):verifyRobust(out)));
}
