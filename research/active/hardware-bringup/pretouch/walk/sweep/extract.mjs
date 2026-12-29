// Synthetic training ONLY. Feature calculation in surfaces.mjs is
// online; this script alone supplies local, geometric supervision.
import {isMainThread} from 'node:worker_threads';
import {join} from 'node:path';
import {collide} from '../course.mjs';
import {execute,open,read,worker} from './pool.mjs';
import {course} from './stream.mjs';
import {replay} from './evaluate.mjs';
import {surfaces,schema} from './surfaces.mjs';

export function supported(c,boxes){
  let id=null;
  for(const b of boxes){
    const x=Math.max(0,Math.abs(c.x-b.x)-b.w/2);
    const y=Math.max(0,Math.abs(c.y-b.y)-b.h/2);
    const z=Math.max(0,Math.abs(c.s-b.s)-b.d/2);
    if(x*x+y*y+z*z>36)continue;
    if(id!==null)return null;
    id=b.id;
  }
  return id;
}

// Label a component by a body sweep at the CURRENT pose, not by looking up
// positive/negative trial membership, future steering, or the closing time.
export function rows({scene,record},{edge=false,balance=false,masked=false}={}){
  const {fields,extras}=schema(edge);
  const {unit:u}=record;
  const simple=u.kind==='static'?'fixed':'imu';
  const modes=['body/straight','body/straight+gain','bodyPanel/straight',
    'bodyGuard/straight+sync+gain'];
  const mode=masked?modes[(u.wearSeed>>>4)%modes.length]:simple;
  const {calibration:cfg,boxes,ticks,origins}=replay(scene,record,mode,true);
  const poses=course(scene).poses;
  const step=surfaces(cfg,true,edge),samples=[];
  for(const [i,{p,f}] of ticks.entries()){
    if(!f)continue;
    const candidates=step(p,f);
    if(!candidates.length)continue;
    const truth=poses[i];
    const ahead={...truth,t:truth.t+1.8,s:truth.s+cfg.speed*1.8};
    const ids=new Set(collide(cfg,boxes,truth,ahead).map(c=>c.id));
    for(const c of candidates){
      const ttc=(c.s-p.s-c.reach)/cfg.speed;
      if(ttc<.09||ttc>1.35)continue;
      // Only supervision, never the input: re-register the already extracted
      // local surface centre at its capture time, as in the held-out judge.
      const [dx,dy]=origins?origins.get(c.t):[0,0];
      const label=Number(ids.has(supported({x:c.x+dx,y:c.y+dy,s:c.s},boxes)));
      if(!c.inputs.every(Number.isFinite)||c.inputs.length!==fields.length+extras.length)
        throw Error('Bad feature row');
      // One positive training example per supported surface, per capture.
      // Emphasize the small band that still allows a timely warning.
      const weight=ttc>=.77&&ttc<=1.18?2:1;
      samples.push([label,weight,...c.inputs]);
    }
  }
  if(balance){
    // So a brief usable glimpse can matter as much as a long easy sequence.
    // Counts affect training weights only, never an inference input.
    const total=[0,0];
    for(const row of samples)total[row[0]]++;
    for(const row of samples)row[1]*=Math.sqrt(14/total[row[0]]);
  }
  return samples;
}

if(!isMainThread&&import.meta.main){
  worker((i,{dir,options})=>{
    const rowsHere=read(dir,i).flatMap(example=>rows(example,options));
    return Float32Array.from(rowsHere.flat());
  });
}else if(import.meta.main){
  const [root,n='8',tag='features']=process.argv.slice(2);
  const options={edge:process.argv.includes('--edge'),balance:process.argv.includes('--balance'),
    masked:process.argv.includes('--masked')};
  const {fields,extras}=schema(options.edge);
  const dir=join(root,'records','fit'),{manifest,run}=open(dir);
  if(manifest.meta.stage!=='fit')throw Error('Not the training split');
  await execute({url:import.meta.url,dir:join(root,tag),jobs:+n,count:run.count,
    payload:{dir,options},files:['extract','surfaces','edge','stream','optical','../course',
      'evaluate','peaks','body-imu','imu','condition','acquisition','assist','panel','shift',
      'blind-body','../../model','../../contact'],
    meta:{source:run.digest,fields,extras,options}});
}
