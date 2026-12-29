import {join} from 'node:path';
import {isMainThread} from 'node:worker_threads';
import {execute,worker,hash} from '../sweep/pool.mjs';
import {cases} from './cases.mjs';
import {identify} from './profiles.mjs';
import {shoot} from './shoot.mjs';

export const size=16;
const local=['capture','profiles','cases','shoot','gait','neck-rig','weak','crop','wires'];
export const files=[...local.map(n=>'../filament/'+n),'imu','optical','stream','body-imu','visibility',
  'acquisition','random','capsule','../engine','../run','../course','../../model','../../contact'];

export function render(entry,opt){
  return {...entry,records:entry.scenes.map(scene=>shoot(scene,entry.unit,opt))};
}
if(import.meta.main&&isMainThread){
  const [root,key,jobs='6']=process.argv.slice(2);
  const {batch,groups,opt}=identify(key),items=cases(batch,groups);
  const trials=items.reduce((n,q)=>n+q.scenes.length,0);
  const meta={key,groups,opt,size,trials,n:items.length,design:hash(JSON.stringify(items))};
  await execute({url:import.meta.url,dir:join(root,'records',key),jobs:Number(jobs),payload:opt,
    count:Math.ceil(items.length/size),input:i=>items.slice(i*size,i*size+size),files,meta});
}else if(import.meta.main)worker((entries,opt)=>entries.map(a=>render(a,opt)));
