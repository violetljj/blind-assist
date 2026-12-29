import {isMainThread} from 'node:worker_threads';
import {join} from 'node:path';
import {capture} from './stream.mjs';
import {execute,worker,hash} from './pool.mjs';
import {build} from './cases.mjs';

if(isMainThread){
  const [root,stage,n='8']=process.argv.slice(2);
  const design=await build(stage),{scenes,units}=design;
  const dual=['twins','exam','stress'].includes(stage);
  const dir=join(root,'records',stage),size=48;
  const files=['record','cases','stream','optical','imu','../engine','../run','../course',
    '../../model','../../contact',stage==='legacy'?'../occupancy/fresh':stage==='exam'?'exam':'random'];
  await execute({url:import.meta.url,dir,jobs:+n,count:Math.ceil(units.length/size),files,
    meta:{stage,dual,design:hash(JSON.stringify(design)),size,scenes:scenes.length,trials:units.length},
    input:i=>units.slice(i*size,(i+1)*size).map(u=>[scenes[u.id],u,dual])});
}else worker(part=>part.map(([scene,u,dual])=>({scene,record:capture(scene,u,dual)})));
