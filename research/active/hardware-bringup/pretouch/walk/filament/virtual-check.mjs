// Fixed optical recordings, 66 ms trim. Only re-render the head camera.
import assert from 'node:assert/strict';
import {join} from 'node:path';
import {isMainThread} from 'node:worker_threads';
import {open,read,execute,worker,versions} from '../sweep/pool.mjs';
import {expected} from '../sweep/choices.mjs';
import {files,loadModel} from './scores.mjs';
import {course} from './wires.mjs';
import {playback,protect,trim} from './judge.mjs';
import {validate} from './shoot.mjs';
import {layouts,compactReader,region} from './transport.mjs';
import {gait} from './gait.mjs';
import {replayMarkers} from './marker.mjs';
import {variants} from './bridge.mjs';
import {render,faults} from './virtual-rig.mjs';
import {replay} from './one-spot.mjs';
import {compare,summarize} from './report.mjs';

const sensor='main-all-far.arc.tile',delay=66;
const sources=files.concat(['transport','report','bridge','virtual-rig','one-spot','virtual-check']
  .map(k=>'../filament/'+k));
const lights=['room','mixed','backlit'];
const trackOne=k=>lights.includes(k)||k.startsWith('mask-')||k==='blind';
const bypass=k=>k==='room'||k.startsWith('start-')||k.startsWith('fixed-');

function reduced(record,profile){
  const cut=region(layouts.trim),read=compactReader(profile,layouts.trim);
  return {frames:record.frames.map(({raw,measured})=>{
    const {depth,band,t,ambient}=raw;
    const trim=read({t,depth,counts:cut(band),ambient});
    return {raw:{t,depth,focus:{trim}},measured};
  })};
}

function estimates(buses,n){
  const cues={},anchors={},used={};
  for(const [key,bus] of Object.entries(buses)){
    const {out,anchor}=replay(bus,n);
    anchors[key]=anchor;
    cues[key]=out.map(x=>x.fade);
    if(trackOne(key)){
      cues[key+'One']=out.map(x=>x.cm);
      used[key+'One']=out.filter(x=>x.used).length;
    }
    if(bypass(key))cues[key+'Raw']=variants(replayMarkers(bus,n,{calibrate:false})).fade;
  }
  return {cues,anchors,used};
}

// Ground truth only after cue generation. Count all ticks including
// expired estimates, and one timely cutoff per positive trajectory.
function diagnostics(poses,stop,cues){
  const cutoff=poses.findLastIndex(p=>p.t<=stop-.8+1e-8);
  assert.ok(cutoff>=0);
  const data={};
  for(const [key,cm] of Object.entries(cues)){
    let total=0;
    for(const [i,p] of poses.entries())total+=Math.abs(p.lean-cm[i]);
    data[key]={n:poses.length,total,off:+(Math.abs(poses[cutoff].lean-cm[cutoff])>3)};
  }
  return data;
}

export function repeat(entry,i,{opt,model}){
  const scene=entry.scenes[i],route=course(scene),record=entry.records[i];
  assert.equal(scene.group,'edge');
  const {unit:u}=entry,profile=validate(opt),poses=gait(route.poses,u.moveSeed,u.gait);
  const unit={...u,offset:u.offset+profile.pitch-6};
  const {cues,anchors,used}=estimates(render(poses,u.auxSeed,unit),poses.length);
  const obs=playback(scene,record,opt,{delay});
  const groups=[{key:'',cm:null},...Object.entries(cues).map(([key,cm])=>({key,cm}))];
  for(const group of groups)group.variants=['trim.centre'];
  const {alarms,points}=protect(obs,reduced(record,profile),model,profile.hz,['trim'],groups);
  const names=Object.fromEntries(Object.entries(alarms).map(([k,v])=>
    [k==='trim.centre'?'centre':k.replace('~trim.centre',''),v]));
  const view={point:obs.point,echo:obs.echo,alarms:names};
  return {...trim(entry),positive:scene.positive,hit:route.hit?.part??null,stop:route.stop,
    views:{trim:view},extra:points.trim,anchors,used,
    errors:scene.positive?diagnostics(poses,route.stop,cues):null};
}

function config(root){
  const dir=join(root,'records',sensor),original=join(root,'dropouts');
  const {manifest,run}=open(dir),ref=open(original);
  const {opt,size}=manifest.meta,first=2304/size,count=576/size;
  const baseline={first,count,opt,db:expected.db,source:run.digest};
  for(const [k,v] of Object.entries(baseline))assert.deepEqual(ref.manifest.meta[k],v);
  assert.equal(count,ref.run.count);
  assert.deepEqual([opt.pitch,opt.hz,opt.exposure,opt.weak],[10,10,22,'tile']);
  return {dir,original,meta:{...baseline,reference:ref.run.digest,delay,faults}};
}

function check(root,out){
  const {original,meta}=config(root),{manifest,run}=open(out);
  assert.deepEqual(manifest.meta,meta);
  assert.deepEqual(manifest.sources,versions(['pool',...sources]));
  const pairs=[],stats={},missing={},ids=new Set();
  for(let i=0;i<meta.count;i++){
    const rows=read(out,i),ref=read(original,i);
    assert.equal(rows.length,ref.length);
    for(const [j,pair] of rows.entries()){
      assert.equal(pair.length,2);
      for(const [s,x] of pair.entries()){
        const y=ref[j][s],a=x.views.trim.alarms,b=y.views.trim.alarms;
        for(const k of ['id','seed','positive','hit','stop','gait','group','family'])
          assert.equal(x[k],y[k]);
        assert.deepEqual(a.centre,b.plus);
        for(const k of lights)assert.deepEqual(a[k],b[k+'Fade~plus']);
      }
      const x=pair[0];
      ids.add(x.id);
      for(const k of faults)missing[k]=(missing[k]??0)+Number(x.anchors[k]===null);
      for(const [k,v] of Object.entries(x.errors)){
        const r=stats[k]??={ticks:0,total:0,off:0,used:0,trips:0};
        r.ticks+=v.n;r.total+=v.total;r.off+=v.off;
        r.used+=x.used[k]??0;r.trips+=+(x.used[k]>0);
      }
      pairs.push(pair);
    }
  }
  assert.equal(pairs.length,576);
  assert.equal(ids.size,576);
  const scores=summarize(pairs).edge,rows={},deltas={};
  for(const [k,v] of Object.entries(scores)){
    const name=k.slice(5),s=stats[name];
    const {n,timely,fp,lost,both}=v;
    rows[name]={n,timely,fp,lost,both};
    if(s)Object.assign(rows[name],{mae:s.total/s.ticks,off:s.off,used:s.used,trips:s.trips});
    if(name==='centre'||name==='room')continue;
    const from=name.endsWith('One')||name.endsWith('Raw')?name.slice(0,-3):'room';
    const {plus,minus,range}=compare(pairs,'trim/'+from,pairs,k,4000);
    deltas[name]={from};
    for(const m of ['timely','fp','lost','both'])deltas[name][m]=[plus[m],minus[m],...range[m]];
  }
  return {digest:run.digest,meta,ticks:stats.room.ticks,missing,rows,deltas};
}

if(import.meta.main&&isMainThread){
  const [root,dest,command='9']=process.argv.slice(2),out=join(dest,'replay');
  if(command==='report')console.log(JSON.stringify(check(root,out)));
  else{
    const {dir,meta}=config(root),model=loadModel(join(root,'..','sweep-20261230'));
    const {first,count,opt}=meta;
    await execute({url:import.meta.url,dir:out,count,jobs:Number(command),meta,
      files:sources,payload:{dir,first,opt,model}});
  }
}else if(import.meta.main)worker((i,ctx)=>
  read(ctx.dir,i+ctx.first).map(a=>a.scenes.map((_,j)=>repeat(a,j,ctx))));
