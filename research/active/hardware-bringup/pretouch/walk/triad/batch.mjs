import {Worker,isMainThread,parentPort} from 'node:worker_threads';
import {availableParallelism} from 'node:os';
import {existsSync,readFileSync,writeFileSync,renameSync,mkdirSync} from 'node:fs';
import {resolve,join} from 'node:path';
import {createHash,randomUUID} from 'node:crypto';
import {execFileSync} from 'node:child_process';
import {tasks,exposures,strategies} from './design.mjs';
import {scenes} from './scenes.mjs';
import {solve} from './experiment.mjs';
import {signature} from '../pool.mjs';
const hash=v=>createHash('sha256').update(v).digest('hex');
function files(){
  const modules=['design','array','temporal','scenes','rigs','experiment','batch'];
  return {...signature(),...Object.fromEntries(modules.map(k=>['triad/'+k,hash(readFileSync(new URL(k+'.mjs',import.meta.url))) ]))};
}
if(!isMainThread){
  parentPort.on('message',job=>parentPort.postMessage(solve(job)));
}else{
  const dir=resolve(process.argv[2]),jobs=+(process.argv[3]??10);
  if(!Number.isInteger(jobs)||jobs<1||jobs>availableParallelism())throw Error('Bad worker count');
  const units=[...tasks(scenes)];
  const sizes=units.map(u=>[...exposures(u)].reduce((n,c)=>n+strategies(u,c).length,0));
  mkdirSync(dir,{recursive:true});
  const manifest=join(dir,'manifest.json'),start=performance.now();
  const sources=files(),platform=[process.platform,process.arch,process.version],key=hash(JSON.stringify({sources,platform,units}));
  const head=execFileSync('git',['rev-parse','HEAD'],{encoding:'utf8'}).trim();
  if(existsSync(manifest)){
    if(!process.argv.includes('--resume')||JSON.parse(readFileSync(manifest)).key!==key)throw Error('Output exists or changed');
  }else writeFileSync(manifest,JSON.stringify({head,key,platform,sources,jobs,units,at:new Date()},null,1),{flag:'wx'});
  const block=i=>join(dir,String(i).padStart(4,'0')+'.jsonl');
  const todo=units.map((_,i)=>i).filter(i=>!existsSync(block(i)));
  let next=0,finished=0;
  const workers=[];
  function processNext(){
    return new Promise((done,reject)=>{
      if(next>=todo.length){done();return}
      const w=new Worker(new URL(import.meta.url));workers.push(w);
      let i;
      function ask(){
        i=todo[next++];
        if(i==null)done();else w.postMessage(units[i]);
      }
      w.once('error',reject);
      w.once('exit',code=>{if(i!=null)reject(Error('Worker exit '+code))});
      w.on('message',data=>{
        try{
          const dest=block(i),part=dest+'.'+randomUUID()+'.part';
          writeFileSync(part,data,{flag:'wx'});renameSync(part,dest);
          finished++;
          if(finished%50===0)console.log({blocks:finished,of:todo.length,seconds:Math.round((performance.now()-start)/1000)});
          ask();
        }catch(e){reject(e)}
      });
      ask();
    });
  }
  try{await Promise.all(Array.from({length:jobs},processNext))}
  finally{await Promise.all(workers.map(w=>w.terminate()))}
  const h=createHash('sha256');
  for(let i=0;i<units.length;i++){
    const s=readFileSync(block(i),'utf8');
    if(s.trimEnd().split('\n').length!==sizes[i])throw Error('Damaged block '+i);
    h.update(s);
  }
  const result={key,head,jobs,computed:finished,reused:units.length-finished,ms:performance.now()-start,
    cpu:process.cpuUsage(),rows:sizes.reduce((n,v)=>n+v,0),digest:h.digest('hex')};
  const summary=join(dir,'run.json');
  if(!existsSync(summary))writeFileSync(summary,JSON.stringify(result,null,2),{flag:'wx'});
  else if(JSON.parse(readFileSync(summary)).digest!==result.digest)throw Error('Digest mismatch');
  console.log(result);
}
