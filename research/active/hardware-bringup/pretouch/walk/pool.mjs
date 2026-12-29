// Deterministic, indexable Cartesian plans. All output paths are relative
// to one explicit run directory. Only the parent process publishes blocks.
import {readFileSync,writeFileSync,mkdirSync,renameSync,existsSync} from 'node:fs';
import {join,resolve} from 'node:path';
import {createHash,randomUUID} from 'node:crypto';
import {Worker,isMainThread,parentPort,workerData} from 'node:worker_threads';
import {availableParallelism} from 'node:os';
import {defaults,simulate} from './engine.mjs';
import {sizes} from './run.mjs';
const digest=data=>createHash('sha256').update(data).digest('hex');
export const coreFiles=['../model','../contact','sense','tof','course','bench','run','engine','pool','cli'];
export function signature(){
  return Object.fromEntries(coreFiles.map(n=>[n,digest(readFileSync(new URL(n+'.mjs',import.meta.url)))]));
}
export const json=(file)=>JSON.parse(readFileSync(file,'utf8').replace(/^\uFEFF/,''));
const assert=(v,msg)=>{if(!v)throw Error(msg)};
const obj=v=>v&&typeof v==='object'&&!Array.isArray(v);

function set(spec,k,value){
  const a=k.split('.');
  if(a.length===1&&['scene','sceneSeed','motion','rho'].includes(k))spec[k]=value;
  else if(a.length===2&&a[0]==='cfg'&&Object.hasOwn(defaults,a[1]))spec.cfg[a[1]]=value;
  else if(a.length===3&&a[0]==='edit'&&/^[a-zA-Z0-9_-]+$/.test(a[1])&&Object.hasOwn(sizes,a[2]))
    spec.edit[a[1]]={...Object.hasOwn(spec.edit,a[1])?spec.edit[a[1]]:{},[a[2]]:value};
  else throw Error('Unsupported grid key '+k);
}

export function expand(plan){
  assert(obj(plan)&&Object.keys(plan).every(k=>['base','grid','groupBy'].includes(k)),'Expected {base,grid,groupBy}');
  const {base={},grid={},groupBy=[]}=plan;
  assert(obj(base)&&obj(grid)&&Array.isArray(groupBy)&&groupBy.every(k=>Object.hasOwn(grid,k)),'Bad plan groups');
  assert(!Object.hasOwn(base,'version'),'Plans use a scene or objects, not a precomputed run');
  for(const field of ['cfg','edit'])if(Object.hasOwn(base,field))assert(obj(base[field]),'Bad '+field);
  const axes=Object.entries(grid);
  let count=1;
  for(const [k,values] of axes){
    assert(Array.isArray(values)&&values.length,'Empty grid axis '+k);
    set({cfg:{},edit:{}},k,values[0]);
    count*=values.length;assert(Number.isSafeInteger(count),'Plan too large');
  }
  function item(id){
    assert(Number.isInteger(id)&&id>0&&id<=count,'Invalid case id');
    let n=id-1;
    const spec={until:'contact',...base,cfg:{...base.cfg},edit:{...base.edit}},values={};
    for(let i=axes.length-1;i>=0;i--){
      const [k,options]=axes[i],v=options[n%options.length];
      values[k]=v;set(spec,k,v);n=Math.floor(n/options.length);
    }
    return {id,spec,values};
  }
  return {count,item,groupBy};
}

function compute(expanded,id){
  const {values,spec}=expanded.item(id);
  try{return {id,values,...simulate(spec).result}}
  catch(err){throw Error('Case #'+id+': '+err.message)}
}

if(!isMainThread&&workerData?.tool==='pretouch-pool'){
  const cases=expand(workerData.plan);
  parentPort.on('message',({start,end})=>{
    const rows=[];
    for(let i=start;i<end;i++)rows.push(compute(cases,i));
    parentPort.postMessage(rows);
  });
}

const blockFile=(dir,i)=>join(dir,'blocks',String(i).padStart(9,'0')+'.jsonl');
function publish(file,data){
  const part=file+'.'+randomUUID()+'.part';
  writeFileSync(part,data,{flag:'wx'});
  renameSync(part,file);
}
function tally(){
  return {count:0,contacts:0,timely:0,late:0,silent:0,unmatched:0,quiet:0,alert:0,steps:0,frames:0,valid:0,zones:0,returns:0,seconds:0};
}
function merge(total,row){
  total[row.outcome]++;total.count++;if(row.hit)total.contacts++;
  for(const k of ['steps','frames','valid','zones','returns'])total[k]+=row[k];
  total.seconds+=row.stop;
}
function *readBlock(dir,meta,start){
  const data=readFileSync(blockFile(dir,start),'utf8').trimEnd();
  let i=start;
  for(const line of data.split('\n')){
    const row=JSON.parse(line);
    assert(row.id===i++,'Invalid row sequence #'+row.id);
    yield row;
  }
  assert(i===Math.min(meta.count+1,start+meta.chunk),'Incomplete block #'+start);
}
function checkIndex(meta){
  assert(Number.isSafeInteger(meta.chunk)&&meta.chunk>0&&meta.chunk<=4096&&
    Number.isSafeInteger(meta.count)&&meta.count>0,'Corrupt block index');
}
export function *scan(dir,meta=json(join(dir,'manifest.json'))){
  checkIndex(meta);
  for(let i=1;i<=meta.count;i+=meta.chunk)yield* readBlock(dir,meta,i);
}
export function recall(dir,id){
  const meta=json(join(dir,'manifest.json'));
  assert(meta.key===key(meta.plan),'Simulator or runtime differs; use a fresh output directory');
  checkIndex(meta);
  const item=expand(meta.plan).item(id);
  const start=1+Math.floor((id-1)/meta.chunk)*meta.chunk;
  const row=[...readBlock(dir,meta,start)][id-start];
  return {...item,row};
}

function summarize(dir,meta){
  const totals=tally(),buckets=new Map(),hash=createHash('sha256'),examples={};
  const {groupBy=[]}=meta.plan;
  for(const row of scan(dir,meta)){
    merge(totals,row);hash.update(JSON.stringify(row)+'\n');
    examples[row.outcome]??=[];
    if(examples[row.outcome].length<5)examples[row.outcome].push(row.id);
    if(groupBy.length){
      const values=Object.fromEntries(groupBy.map(k=>[k,row.values[k]])),k=JSON.stringify(values);
      if(!buckets.has(k))buckets.set(k,{values,...tally()});
      merge(buckets.get(k),row);
    }
  }
  return {digest:hash.digest('hex'),totals,examples,groups:[...buckets.values()]};
}
function key(plan){
  return digest(JSON.stringify([plan,signature(),process.version,process.platform,process.arch]));
}
export async function sweep(plan,directory,{jobs,chunk,resume=false}={}){
  const start=performance.now();
  const dir=resolve(directory),cases=expand(plan);
  jobs??=Math.min(6,availableParallelism());
  assert(Number.isInteger(jobs)&&jobs>0&&jobs<=availableParallelism(),'Invalid --jobs');
  const path=join(dir,'manifest.json');
  let meta;
  if(existsSync(path)){
    assert(resume,'Run exists. Use --resume or a fresh output directory.');
    meta=json(path);checkIndex(meta);
    assert(meta.key===key(plan)&&meta.key===key(meta.plan)&&meta.count===cases.count,'Different plan, engine or runtime');
    assert(!chunk||chunk===meta.chunk,'Keep original --chunk for resume');
    chunk=meta.chunk;
  }else{
    chunk??=Math.max(1,Math.min(12,Math.ceil(cases.count/(jobs*4))));
    assert(Number.isInteger(chunk)&&chunk>=1&&chunk<=4096,'Invalid --chunk');
    mkdirSync(join(dir,'blocks'),{recursive:true});
    meta={plan,count:cases.count,chunk,key:key(plan),sources:signature(),node:process.version,at:new Date().toISOString()};
    writeFileSync(path,JSON.stringify(meta,null,2),{flag:'wx'});
  }
  let next=1,created=0,reused=0;
  const workers=[];
  function claim(){
    while(next<=cases.count){
      const first=next;next+=chunk;
      const end=Math.min(next,cases.count+1);
      if(existsSync(blockFile(dir,first))){
        assert(resume,'Unexpected files, choose a fresh directory');
        reused+=end-first;
      }else return {start:first,end};
    }
    return null;
  }
  function commit(job,rows){
    publish(blockFile(dir,job.start),rows.map(r=>JSON.stringify(r)+'\n').join(''));
    created+=rows.length;
  }
  function consume(){
    return new Promise((done,reject)=>{
      let current=claim();
      if(!current){done();return}
      const w=new Worker(new URL(import.meta.url),{workerData:{tool:'pretouch-pool',plan},execArgv:[]});
      workers.push(w);
      w.once('error',reject);
      w.once('exit',code=>{if(current)reject(Error('Worker stopped: '+code))});
      w.on('message',rows=>{
        try{
          commit(current,rows);current=claim();
          if(!current)done();else w.postMessage(current);
        }catch(err){reject(err)}
      });
      w.postMessage(current);
    });
  }
  if(jobs===1){
    for(let j=claim();j;j=claim()){
      const rows=[];
      for(let i=j.start;i<j.end;i++)rows.push(compute(cases,i));
      commit(j,rows);
    }
  }else{
    try{await Promise.all(Array.from({length:jobs},consume))}
    finally{await Promise.all(workers.map(w=>w.terminate()))}
  }
  const result=summarize(dir,meta);
  const timings={created,reused,jobs,wallMs:performance.now()-start};
  const report=join(dir,'summary.json');
  if(existsSync(report)){
    const {timings:old,...recorded}=json(report);
    assert(JSON.stringify(recorded)===JSON.stringify(result),'Recorded rows or aggregates have changed');
  }
  else publish(report,JSON.stringify({...result,timings},null,2)+'\n');
  return {...result,timings};
}
