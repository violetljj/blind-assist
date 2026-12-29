// Retrospective camera dropout test, performed on the SAME optical
// exposures and raster seeds. No new ToF, no future head displacement.
import {join} from 'node:path';
import {isMainThread} from 'node:worker_threads';
import {open,read,execute,worker} from '../sweep/pool.mjs';
import {expected} from '../sweep/choices.mjs';
import {course} from './wires.mjs';
import {playback,protect,trim} from './judge.mjs';
import {files,loadModel} from './scores.mjs';
import {validate} from './shoot.mjs';
import {layouts,compactReader,region} from './transport.mjs';
import {gait,kinds} from './gait.mjs';
import {neckTrace} from './neck.mjs';
import {routes} from './neck-bench.mjs';
import {pixelMarker} from './pixels-camera.mjs';
import {variants} from './bridge.mjs';
import {summarize} from './report.mjs';
import {changes} from './review.mjs';
import {body} from '../../model.mjs';
import {sweep} from '../../contact.mjs';

const lights=['room','mixed','backlit'];
const sensor='main-all-far.arc.tile';
const EPS=1e-8;

// Counterfactual scoring only. Freeze x, duck and lean at the last delivered
// tick and go straight. This test does not modify the actual collision label.
export function straight(track,t){
  const p=track.poses.findLast(p=>p.t<=t+EPS);
  if(!p)throw Error('No pose at cutoff');
  const {x,y,s,w,h,d}=track.boxes[0];
  const box={lo:[x-w/2,y-h/2,s-d/2],hi:[x+w/2,y+h/2,s+d/2]};
  return body(track.cfg.height-p.duck,p.lean).some(a=>{
    const from=[p.x+a.p[0],a.p[1],p.s],to=[from[0],from[1],400];
    return !!sweep(from,to,a.r,box);
  });
}
function errors(poses,array){
  const record={n:poses.length,total:0,off:0,side:0,large:0};
  for(const [i,p] of poses.entries()){
    const cm=array[i],d=Math.abs(cm-p.lean);
    record.total+=d;record.off+=+(d>3);record.large+=+(d>6);
    record.side+=+(Math.abs(p.lean)>=3&&Math.abs(cm)>=3&&p.lean*cm<0);
  }
  return record;
}
function estimates(poses,seed,unit){
  const all={};
  for(const light of lights){
    const raw=pixelMarker(poses,seed,{name:'normal',unit,light});
    const {instant,hold,fade}=variants(raw);
    all[light]=instant;all[light+'Hold']=hold;all[light+'Fade']=fade;
  }
  return all;
}
function metrics(a,b){
  for(const k in b)a[k]=(a[k]??0)+b[k];
}
function reduced(old,profile){
  const cut=region(layouts.trim),read=compactReader(profile,layouts.trim);
  return {frames:old.frames.map(({raw,measured})=>{
    const {depth,band,t,ambient}=raw;
    const trim=read({t,depth,counts:cut(band),ambient});
    return {raw:{t,depth,focus:{trim}},measured};
  })};
}
export function repeat(entry,i,{opt,model}){
  const scene=entry.scenes[i],route=course(scene),record=entry.records[i];
  if(scene.group!=='edge')throw Error('Expected edge control');
  const {unit:u}=entry,profile=validate(opt),poses=gait(route.poses,u.moveSeed,u.gait);
  const unit={...u,offset:u.offset+profile.pitch-6};
  const cues={...estimates(poses,u.auxSeed,unit),
    fused:neckTrace(poses,u.auxSeed,{name:'normal',unit}).fused,truth:poses.map(p=>p.lean)};
  const diagnostics=Object.fromEntries(Object.entries(cues).map(([k,v])=>[k,errors(poses,v)]));
  const views={},onCourse={};
  for(const [channel,delay] of [['window',33],['trim',66]]){
    const obs=playback(scene,record,opt,{delay});
    const groups=[{key:'',cm:null},...Object.entries(cues).map(([key,cm])=>({key,cm}))];
    for(const g of groups)g.variants=['D',channel+'.centre'];
    const source=channel==='window'?record:reduced(record,profile);
    const {alarms}=protect(obs,source,model,profile.hz,[channel],groups);
    const names={},projected={};
    for(const [m,x] of Object.entries(alarms)){
      const name=m.replace(channel+'.centre','plus');
      names[name]=x;
      if(!scene.positive&&x.first!==null)projected[name]=straight(route,x.first);
    }
    views[channel]={point:obs.point,echo:obs.echo,alarms:names};
    onCourse[channel]=projected;
  }
  return {...trim(entry),positive:scene.positive,hit:route.hit?.part??null,stop:route.stop,views,
    diagnostics,onCourse,straightAtCutoff:scene.positive&&straight(route,route.stop-.8)};
}

function stressTest(){
  const results={};
  // 144 four-second records, all four movement couplings crossed with
  // three wearable disturbances for each base cycle. Two cycles.
  for(let i=0;i<144;i++){
    const {poses:p,type,key,offset}=routes(i,750391);
    const poses=gait(p,key,kinds[Math.floor(i/6)%4]);
    const kind=['static','walk','rough'][Math.floor(i/24)%3];
    const unit={kind,offset:offset+4,wearSeed:key^0x7ed26fe9};
    const data=estimates(poses,key,unit);
    for(const group of ['all',type]){
      const out=results[group]??={};
      for(const [name,x] of Object.entries(data)){
        metrics(out[name]??={},errors(poses,x));
      }
    }
  }
  return results;
}
export function check(root){
  const dir=join(root,'dropouts'),{run,manifest}=open(dir);
  const reference=join(root,'scores',sensor,'vision');
  if(open(reference).run.digest!==manifest.meta.original)throw Error('Vision source drift');
  if(open(join(root,'records',sensor),false).run.digest!==manifest.meta.source)
    throw Error('Optical source drift');
  const pairs=[];
  for(let i=0;i<run.count;i++){
    const slab=read(dir,i),base=read(reference,i+manifest.meta.first);
    for(const [j,pair] of slab.entries()){
      for(const [idx,row] of pair.entries()){
        const original=base[j][idx];
        if(original.id!==row.id||original.positive!==row.positive)throw Error('Wrong scene');
        for(const k of lights.concat(['fused','truth'])){
          for(const suffix of ['','~plus']){
            const a=original.views.main.alarms[k+suffix.replace('plus','window.centre')];
            const b=row.views.window.alarms[k+suffix];
            if(!a||!b||JSON.stringify(a)!==JSON.stringify(b))throw Error('Different camera path');
          }
        }
      }
      pairs.push(pair);
    }
  }
  if(pairs.length!==576)throw Error('Missing controls');
  const extras={};
  for(const [a,b] of pairs){
    for(const name of ['all',a.family]){
      const row=extras[name]??={n:0,straight:0,projected:{},errors:{}};
      row.n++;row.straight+=+a.straightAtCutoff;
      for(const [m,data] of Object.entries(a.diagnostics))metrics(row.errors[m]??={},data);
      for(const [m,previous] of Object.entries(b.onCourse.window)){
        metrics(row.projected[m]??={},{warnings:1,onCourse:+previous});
      }
    }
  }
  const compare={};
  for(const light of lights)for(const suffix of ['Hold','Fade']){
    const key='window/'+light;
    compare[light+suffix]=changes(pairs,key+'~plus',pairs,key+suffix+'~plus');
  }
  return {digest:run.digest,metrics:summarize(pairs).edge,byTime:summarize(pairs,'family'),extras,compare};
}
if(import.meta.main&&isMainThread){
  const [root,command='8']=process.argv.slice(2);
  if(command==='stress')console.log(JSON.stringify(stressTest()));
  else if(command==='report')console.log(JSON.stringify(check(root)));
  else{
    const dir=join(root,'records',sensor),{manifest,run}=open(dir);
    const {opt,size}=manifest.meta,model=loadModel(join(root,'..','sweep-20261230'));
    const first=2304/size,count=576/size;
    const original=open(join(root,'scores',sensor,'vision')).run.digest;
    await execute({url:import.meta.url,dir:join(root,'dropouts'),count,jobs:Number(command),
      payload:{dir,first,opt,model},files:files.concat(['dropouts','bridge','transport','neck-bench',
        'report','review','trial','capture','profiles','cases'].map(k=>'../filament/'+k)),
      meta:{first,count,opt,db:expected.db,source:run.digest,original}});
  }
}else if(import.meta.main)worker((i,ctx)=>
  read(ctx.dir,i+ctx.first).map(a=>a.scenes.map((_,j)=>repeat(a,j,ctx))));
