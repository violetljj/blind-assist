import {isMainThread} from 'node:worker_threads';
import {join} from 'node:path';
import {capture} from './stream.mjs';
import {execute,worker,hash} from './pool.mjs';
import {build} from './cases.mjs';
import {sourceFor,profiles} from './acquisition.mjs';

if(isMainThread){
  const [root,stage,n='8']=process.argv.slice(2);
  const targeted=stage==='shoulder';
  const source=sourceFor(stage),profile=targeted?profiles.field:profiles[stage];
  const plan=targeted?(await import('./shoulders.mjs')).shoulders():await build(source);
  const length=profile?.pairs*2;
  const design=length?{scenes:plan.scenes.slice(0,length),units:plan.units.filter(u=>u.id<length)}:plan;
  const {scenes,units}=design;
  const dual=!!profile||['twins','exam','stress'].includes(stage);
  const dir=join(root,'records',stage),size=48;
  const files=['record','acquisition','cases','stream','optical','imu','../engine','../run','../course',
    '../../model','../../contact',stage==='legacy'?'../occupancy/fresh':stage==='exam'?'exam':'random'];
  if(targeted)files.push('shoulders');
  await execute({url:import.meta.url,dir,jobs:+n,count:Math.ceil(units.length/size),files,
    meta:{stage,dual,profile,design:hash(JSON.stringify(design)),size,scenes:scenes.length,trials:units.length},
    payload:{dual,profile},input:i=>units.slice(i*size,(i+1)*size).map(u=>[scenes[u.id],u])});
}else worker((part,{dual,profile})=>part.map(([scene,u])=>({scene,record:capture(scene,u,dual,profile)})));
