// Resumable deterministic block processing. The coordinator alone publishes
// outputs. A block must be atomically complete before resuming from it.
import {Worker,isMainThread,parentPort,workerData} from 'node:worker_threads';
import {availableParallelism} from 'node:os';
import {execFileSync} from 'node:child_process';
import {readFileSync,writeFileSync,mkdirSync,renameSync,existsSync} from 'node:fs';
import {join} from 'node:path';
import {createHash,randomUUID} from 'node:crypto';
import {serialize,deserialize} from 'node:v8';
import {deflateRawSync,inflateRawSync} from 'node:zlib';

export const hash=x=>createHash('sha256').update(x).digest('hex');
export const json=file=>JSON.parse(readFileSync(file,'utf8').replace(/^\uFEFF/,''));
export const encode=x=>deflateRawSync(serialize(x),{level:1});
export const decode=x=>deserialize(inflateRawSync(x));
export const block=(dir,i)=>join(dir,String(i).padStart(5,'0')+'.bin');
export const read=(dir,i)=>decode(readFileSync(block(dir,i)));
export const versions=paths=>Object.fromEntries(paths.map(name=>
  [name,hash(readFileSync(new URL(name+'.mjs',import.meta.url)))]));
function put(file,data){
  const tmp=file+'.'+randomUUID()+'.tmp';
  writeFileSync(tmp,data,{flag:'wx'});renameSync(tmp,file);
}
export function open(dir,verify=true){
  const manifest=json(join(dir,'plan.json')),run=json(join(dir,'run.json'));
  if(run.key!==hash(JSON.stringify(manifest)))throw Error('Changed manifest in '+dir);
  if(verify){
    for(let i=0;i<run.hashes.length;i++)
      if(hash(readFileSync(block(dir,i)))!==run.hashes[i])throw Error('Damaged block '+i);
    if(run.hashes.length!==manifest.count||run.digest!==hash(run.hashes.join('')))
      throw Error('Damaged run '+dir);
  }
  return {manifest,run};
}

export async function execute({url,dir,jobs,count,payload,files,meta={},input=i=>i}){
  if(!isMainThread)throw Error('Coordinator only');
  if(!Number.isInteger(jobs)||jobs<1||jobs>Math.min(12,availableParallelism()))throw Error('Bad jobs');
  const plan={sources:versions(['pool',...files]),platform:[process.platform,process.arch,
    process.version],count,meta};
  const key=hash(JSON.stringify(plan));
  const file=join(dir,'plan.json'),summary=join(dir,'run.json');
  mkdirSync(dir,{recursive:true});
  if(existsSync(file)){
    if(!process.argv.includes('--resume')||hash(JSON.stringify(json(file)))!==key)
      throw Error('Output exists or changed: '+dir);
  }else put(file,JSON.stringify(plan,null,1));
  const head=execFileSync('git',['rev-parse','HEAD'],{encoding:'utf8'}).trim();
  const start=performance.now(),at=new Date(),cpu=process.cpuUsage(),pool=[];
  const parts=Array.from({length:count},(_,i)=>i).filter(i=>!existsSync(block(dir,i)));
  let done=0,next=0;
  const lane=()=>new Promise((resolve,reject)=>{
    if(next>=parts.length)return resolve();
    const w=new Worker(new URL(url),{workerData:payload});pool.push(w);
    let i;
    function advance(){
      i=parts[next++];
      if(i===undefined)resolve();else w.postMessage(input(i));
    }
    w.once('error',reject);
    w.once('exit',code=>{if(i!==undefined)reject(Error('Worker exit '+code))});
    w.on('message',result=>{
      try{
        put(block(dir,i),result);
        if(++done%50===0)console.log(done+'/'+parts.length,Math.round((performance.now()-start)/1000)+'s');
        advance();
      }catch(e){reject(e)}
    });
    advance();
  });
  try{await Promise.all(Array.from({length:jobs},lane))}
  finally{await Promise.all(pool.map(w=>w.terminate()))}
  const hashes=Array.from({length:count},(_,i)=>hash(readFileSync(block(dir,i))));
  const run={head,key,jobs,count,computed:done,at,wallMs:performance.now()-start,
    cpu:process.cpuUsage(cpu),digest:hash(hashes.join(''))};
  if(existsSync(summary)){
    if(json(summary).digest!==run.digest)throw Error('Digest changed');
  }else put(summary,JSON.stringify({...run,hashes},null,1));
  console.log(run);
}

export function worker(fn){
  if(isMainThread)throw Error('Worker only');
  parentPort.on('message',item=>parentPort.postMessage(encode(fn(item,workerData))));
}
