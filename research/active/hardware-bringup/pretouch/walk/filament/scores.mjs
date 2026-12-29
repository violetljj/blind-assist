import {isMainThread} from 'node:worker_threads';
import {join} from 'node:path';
import {execute,open,hash,json,worker,read} from '../sweep/pool.mjs';
import {course} from '../sweep/stream.mjs';
import {expected} from '../sweep/choices.mjs';
import {playback,assess,trim} from './judge.mjs';
import {gait} from './gait.mjs';
import {neckTrace} from './neck.mjs';
import {marker,replayMarkers} from './marker.mjs';
import {images} from './marker-camera.mjs';
import {stripe,variants} from './stripe.mjs';
import {validate} from './shoot.mjs';
const EPS=1e-8;
export function loadModel(where){
  const db=json(join(where,'models/db.json'));
  if(hash(JSON.stringify(db))!==expected.db)throw Error('Wrong depth model');
  return db;
}

function offsetQuality(track,cm,visible){
  const {poses,stop}=track;
  let sum=0,t=0,n=0,bad=0,peak=0,sign=0,cross=0;
  for(const [i,p] of poses.entries()){
    const e=Math.abs(p.lean-cm[i]);
    sum+=e;n++;peak=Math.max(peak,e);
    if(e>3)bad++;
    if(Math.abs(p.lean)>=3){cross++;sign+=+(Math.sign(cm[i])===Math.sign(p.lean))}
    if(p.t<=stop-.8+EPS)t=i;
  }
  return {sum,n,bad,sign,cross,peak,seen:visible?.filter(v=>v.ok).length??n,
    before:cm[t]-poses[t].lean,available:visible?.[t].ok??true,actual:poses[t].lean};
}

function offsets(track,u,scope){
  const poses=gait(track.poses,u.moveSeed,u.gait);
  const seed=u.auxSeed,profile={name:'normal',unit:u};
  const normal=images(poses,seed,profile),dots=replayMarkers(normal,poses.length);
  const {angle,delta,fused}=neckTrace(poses,seed,profile);
  const out={angle,delta,fused,dots:dots.map(x=>x.cm),truth:poses.map(p=>p.lean)};
  const valid={dots};
  if(scope==='heads'){
    const stress={...profile,name:'stress'},harsh=marker(poses,seed,stress);
    const extra=neckTrace(poses,seed,stress);
    Object.assign(out,{
      middle:replayMarkers(normal,poses.length,{useYaw:false}).map(x=>x.cm),
      hardDots:harsh.map(x=>x.cm),hardImu:extra.fused,
      bin:dots.map(x=>Math.abs(x.cm)>=3?6*Math.sign(x.cm):0),
      cal:neckTrace(poses,seed,{...profile,calibrated:true}).fused
    });
    valid.hardDots=harsh;
  }
  const all={zero:poses.map(()=>0),...out};
  return {out,quality:Object.fromEntries(Object.entries(all).map(([k,v])=>
    [k,offsetQuality(track,v,valid[k])]))};
}

export function protocol(tag,opt){
  const main={key:'main',channel:'main',methods:['D','thin','ratio']};
  const set=[main];
  if(tag==='screen'||tag==='readout'){
    main.methods.push('p1','R','single','bare');
    set.push({key:'near',channel:'near',methods:['D','thin']});
    if(opt.weak)for(const channel of ['low','line','track','window']){
      set.push({key:channel,channel,methods:['D','thin']});
    }
    if(opt.weak)set.push({key:'bus',channel:'window',delay:83,methods:['D','thin']});
  }else if(tag==='tile'||tag==='combine'){
    if(opt.weak!=='tile')throw Error('No cropped signal recorded');
    for(const channel of ['near','window',...(tag==='tile'?variants:['sweep'])]){
      set.push({key:channel,channel,methods:['D','thin'],offsets:
        tag==='combine'&&channel==='sweep'?'join':null});
    }
    set.push({key:'slow',channel:'sweep',delay:83,methods:['D']});
  }else if(tag==='heads'||tag==='join'){
    if(opt.mount==='forehead'||opt.mount==='rigid')throw Error('Expected chest position');
    main.offsets=tag;
    if(tag==='join'&&opt.weak)set.push({key:'window',channel:'window',methods:['D','thin'],offsets:tag});
  }else if(tag!=='core')throw Error('Bad replay tag '+tag);
  return set;
}
export function one(entry,idx,ctx,trace=null){
  const scene=entry.scenes[idx],record=entry.records[idx],u=entry.unit;
  const {opt,model,design}=ctx;
  const row={...trim(entry),positive:scene.positive,hit:null,stop:0,views:{}};
  if(design.some(r=>variants.includes(r.channel))){
    const update=stripe(validate(opt));
    for(const {raw} of record.frames)raw.focus=update(raw);
  }
  let cues;
  for(const {key,channel,delay=33,methods,offsets:scope} of design){
    const obs=playback(scene,record,opt,{channel,delay,signal:methods.includes('ratio')});
    const groups=[{key:'',methods}];
    if(scope){
      cues??=offsets(course(scene),u,scope);
      row.quality=cues.quality;
      for(const [key,cm] of Object.entries(cues.out)){
        const methods=scope==='join'?['D','thin']:['D'];
        groups.push({key,methods,cm});
      }
    }
    const alarms=assess(obs,model,groups,trace&&((name,v)=>trace(key,name,v)));
    row.hit=obs.hit?.part??null;row.stop=obs.stop;
    row.views[key]={point:obs.point,echo:obs.echo,any:obs.any,alarms};
  }
  return row;
}
export function inspect(entry,ctx){
  const trial=entry.scenes.map((_,i)=>one(entry,i,ctx));
  const [a,b]=trial;
  if(a.positive!==!!b||!!b?.positive||a.positive!==!!a.hit||b?.hit)throw Error('Unpaired event');
  return trial;
}

export const files=['scores','flow','judge','shoot','weak','gait','neck','neck-rig','marker','stripe','crop',
  'marker-camera','thin','thin-signal'].map(n=>'../filament/'+n).concat([
    'stream','acquisition','choices','online','relay','blind-body','body-imu','hints',
    'imu','travel','condition','optical','wearable','ribbon','lanes','edge','surfaces','trees',
    'dispatch','../occupancy/harness','../occupancy/points','../engine','../run','../course',
    '../../model','../../contact']);
if(import.meta.main&&isMainThread){
  const [root,key,tag,n='6']=process.argv.slice(2);
  const dir=join(root,'records',key),{manifest,run}=open(dir);
  const {opt,trials}=manifest.meta;
  const design=protocol(tag,opt),model=loadModel(join(root,'..','sweep-20261230'));
  await execute({url:import.meta.url,dir:join(root,'scores',key,tag),jobs:Number(n),count:run.count,
    payload:{dir,opt,design,model},files,meta:{key,tag,opt,design,trials,db:expected.db,source:run.digest}});
}else if(import.meta.main)worker((i,ctx)=>read(ctx.dir,i).map(q=>inspect(q,ctx)));
