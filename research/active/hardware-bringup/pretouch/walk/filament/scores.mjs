import {isMainThread} from 'node:worker_threads';
import {join} from 'node:path';
import {execute,open,hash,json,worker,read} from '../sweep/pool.mjs';
import {course} from './wires.mjs';
import {expected} from '../sweep/choices.mjs';
import {playback,assess,trim,protect} from './judge.mjs';
import {gait} from './gait.mjs';
import {neckTrace} from './neck.mjs';
import {marker,replayMarkers} from './marker.mjs';
import {images} from './marker-camera.mjs';
import {stripe,variants} from './stripe.mjs';
import {uncertain} from './status.mjs';
import {stress} from './cnh.mjs';
import {bandReader} from './weak.mjs';
import {pixelMarker} from './pixels-camera.mjs';
import {validate} from './shoot.mjs';
import {folded,replayFold} from './fold.mjs';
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
  if(scope==='vision'){
    for(const light of ['room','mixed','backlit']){
      const stream=pixelMarker(poses,seed,{...profile,light});
      valid[light]=stream;out[light]=stream.map(v=>v.cm);
    }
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
  }else if(tag==='rescue'||tag==='bundle'||tag==='delay'){
    if(opt.weak!=='tile')throw Error('No compact sample');
    main.methods=['D'];
    main.channels=tag==='rescue'?['near','window','local','sweep','steady','singleFrame','faint']:
      ['near','steady','faint'];
    if(tag==='rescue')for(const channel of ['steady','singleFrame','faint'])
      set.push({key:channel,channel,methods:['D','ratio']});
    if(tag==='bundle')main.offsets='join';
    if(tag==='delay')main.delay=83;
  }else if(['port','joint','pressure','lag','vision'].includes(tag)){
    if(opt.weak!=='tile')throw Error('No compact sample');
    if(['joint','vision'].includes(tag)){
      if(validate(opt).mount!=='chest')throw Error('Head channel requires chest camera');
      main.offsets=tag;
    }
    main.methods=['D'];
    main.channels=tag==='pressure'?['window','mild','harsh','star','dimStar']:
      tag==='port'?['near','window','star','local','sweep']:['window','star'];
    main.zones=tag==='port'?['centre','within']:['centre'];
    if(tag==='lag')main.delay=83;
  }else if(tag==='status'){
    if(!opt.weak)throw Error('Missing provisional distances');
    main.methods=['D'];
    main.channels=['provisional','paired','witness','either'];
    for(const channel of main.channels)set.push({key:channel,channel,methods:['D']});
  }else if(tag==='fold'||tag==='twin'){
    if(validate(opt).mount!=='chest')throw Error('Expected chest rig');
    main.methods=['D'];
    set.push({key:'mask',channel:'mask',methods:['D'],offsets:tag});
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
  if(design.some(r=>r.channels?.includes('provisional'))){
    const read=uncertain(validate(opt));
    for(const {raw} of record.frames){
      const {t,depth,weak:{low:candidates}}=raw;
      raw.focus={provisional:candidates,...read({t,depth,candidates})};
    }
  }else if(design.some(r=>r.channels||variants.includes(r.channel))){
    const profile=validate(opt),update=stripe(profile);
    const extended=design.some(r=>r.channels?.includes('star'));
    const check=bandReader(profile),radial=bandReader(profile,true),tests=design.some(r=>r.channels?.includes('mild'));
    const checks={mild:bandReader(profile),harsh:bandReader(profile),dimStar:bandReader(profile,true)};
    const withStripe=!extended||design.some(r=>r.channels?.includes('local'));
    for(const {raw} of record.frames){
      const {depth,t,tile,band,ambient}=raw;
      const current=raw.focus=withStripe?update({depth,t,tile,ambient}):{};
      if(!extended)continue;
      const measured={depth,t,counts:band,ambient};
      const exact=check(measured);
      if(exact.length!==raw.weak.window.length||exact.some((v,j)=>v!==raw.weak.window[j]))
        throw Error('Compact packet drift');
      current.star=radial(measured);
      if(tests){
        for(const kind of ['mild','harsh']){
          const shifted=stress({depth,t,tile:band,ambient},{kind,seed:u.seed^0x36ac12fd});
          const mix={depth,t,counts:shifted.tile,ambient:shifted.ambient};
          current[kind]=checks[kind](mix);
          if(kind==='harsh')current.dimStar=checks.dimStar(mix);
        }
      }
    }
  }
  let cues;
  for(const {key,channel,channels,zones,delay=33,methods,offsets:scope} of design){
    const obs=playback(scene,record,opt,{channel,delay,signal:methods.includes('ratio')});
    const groups=[{key:'',methods}];
    if(scope==='fold'||scope==='twin'){
      const two=scope==='twin',track=course(scene),stream=folded(track,u,opt,record,two);
      row.quality={};
      for(const id of two?['twin','middle']:['fold']){
        const values=replayFold(track,stream,{...opt,two,yaw:id!=='middle'},delay),cm=values.map(v=>v.cm);
        row.quality[id]=offsetQuality(track,cm,values);
        groups.push({key:id,methods:['D'],cm});
      }
      groups.push({key:'truth',methods:['D'],cm:track.poses.map(p=>p.lean)});
    }else if(scope&&(scope!=='vision'||scene.group==='edge')){
      const installed={...u,offset:u.offset+validate(opt).pitch-6};
      cues??=offsets(course(scene),installed,scope);
      row.quality=cues.quality;
      for(const [key,cm] of Object.entries(cues.out)){
        const methods=scope==='join'?['D','thin']:['D'];
        groups.push({key,methods,cm});
      }
    }
    const track=trace&&((name,v)=>trace(key,name,v));
    if(channels){
      const list=groups.map(({key,cm})=>({key,cm,variants:['D',...channels.flatMap(c=>
        (zones??(scope?['within']:['centre','within','margin'])).map(g=>c+'.'+g))]}));
      const {alarms,points}=protect(obs,record,model,validate(opt).hz,channels,list,track);
      row.hit=obs.hit?.part??null;row.stop=obs.stop;
      row.views[key]={point:obs.point,echo:obs.echo,any:obs.any,alarms,extra:points};
      continue;
    }
    const alarms=assess(obs,model,groups,track);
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
  'marker-camera','thin','thin-signal','supplement','fold','status'].map(n=>'../filament/'+n).concat([
    '../filament/wires','../filament/cnh','../filament/pixels','../filament/pixels-camera',
    'capsule','stream','acquisition','choices','online','relay','blind-body','body-imu','hints',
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
