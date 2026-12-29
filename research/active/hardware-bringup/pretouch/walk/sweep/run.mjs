import {isMainThread} from 'node:worker_threads';
import {join} from 'node:path';
import {execute,read,open,json,hash,worker} from './pool.mjs';
import {sweep} from './evaluate.mjs';
import {recipe} from './recipe.mjs';

export function context(root,design){
  const branches=design.branches.map(branch=>{
    if(branch.name==='geometry')return {...branch,sha256:null,model:null};
    const model=json(join(root,'models',branch.name+'.json'));
    const sha256=hash(JSON.stringify(model));
    if((branch.sha&&branch.sha!==sha256)||
        sha256!==json(join(root,'models',branch.name+'.meta.json')).sha256)
      throw Error('Changed fit '+branch.name);
    return {...branch,sha256,model};
  });
  const names=[...design.base,...branches.flatMap(b=>Object.keys(b.config))];
  if(names.length!==new Set(names).size)throw Error('Repeated name');
  return {...design,branches,names};
}

if(!isMainThread&&import.meta.main){
  worker((i,{dir,ctx})=>read(dir,i).map(item=>sweep(item,ctx)));
}else if(import.meta.main){
  const [root,stage,name,n='8']=process.argv.slice(2);
  const dir=join(root,'records',stage),{manifest,run}=open(dir);
  if(stage!==manifest.meta.stage)throw Error('Source mismatch');
  const design=recipe(name,stage),ctx=context(root,design);
  const sources=ctx.branches.map(b=>b.sha256);
  const files=['run','recipe','evaluate','lanes','ribbon','surfaces','trees','stream','optical',
    'assist','panel','shift','imu','peaks','edge','blind-body','relay','choices',
    'body-imu','acquisition','condition','dispatch','travel','online','hints',
    '../../model','../../contact','../occupancy/design','../occupancy/harness','../occupancy/points',
    '../occupancy/contour','../occupancy/patch','../occupancy/volume','../run','../engine','../course'];
  await execute({url:import.meta.url,dir:join(root,'results',stage,name),jobs:+n,count:run.count,
    payload:{dir,ctx},files,meta:{stage,name,source:run.digest,trials:manifest.meta.trials,
      design,sources,names:ctx.names}});
}
