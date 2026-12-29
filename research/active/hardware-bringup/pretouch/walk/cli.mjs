import {existsSync,readFileSync,writeFileSync,mkdirSync} from 'node:fs';
import {join,resolve} from 'node:path';
import {createInterface} from 'node:readline';
import {isDeepStrictEqual} from 'node:util';
import {simulate,courses,defaults,VERSION} from './engine.mjs';
import {limits,sizes} from './run.mjs';
import {sweep,expand,scan,recall,json} from './pool.mjs';

const help=`node cli.mjs COMMAND [arguments]   (Node 22+, no dependencies)
  list                                      routes, defaults, ranges
  run [SPEC] [--out DIR] [--at SEC]         SPEC: inline JSON | file | - (stdin)
  stream                                    JSON Lines on stdin -> one result per line
  plan PLAN                                 validate axes and count cases only
  sweep PLAN DIR [--jobs N] [--chunk N] [--resume]
  find DIR [outcome] [--limit N]            read results only; no simulation
  replay DIR ID --out DIR [--at SEC]        verify row; save full run and frame
  verify DIR                                rescan summary and recorded engine hash
Examples: run '{"scene":1,"motion":"return"}'   /   find DIR unmatched
All output is JSON except help. Diagnostics and failures use stderr.`;
const out=v=>console.log(JSON.stringify(v));
function arg(v,msg){if(!v)throw Error(msg)}
function parse(argv){
  const [cmd,...rest]=argv,args=[],flags={};
  const allowed={run:['out','at'],replay:['out','at'],sweep:['chunk','jobs','resume'],find:['limit']};
  for(let i=0;i<rest.length;i++){
    const token=rest[i];
    if(!token.startsWith('--')){args.push(token);continue}
    const k=token.slice(2);arg(allowed[cmd]?.includes(k)&&!Object.hasOwn(flags,k),'Unexpected '+token);
    if(k==='resume'){flags.resume=true;continue}
    const raw=rest[++i];arg(raw&&!raw.startsWith('--'),'Missing value for '+token);
    if(k==='out')flags.out=raw;
    else{
      const v=Number(raw);
      arg(Number.isFinite(v)&&(k==='at'?v>=0:Number.isInteger(v)&&v>=1),'Bad '+token);
      flags[k]=v;
    }
  }
  return {cmd,args,flags};
}
function read(v){
  if(v==='-')return JSON.parse(readFileSync(0,'utf8').replace(/^\uFEFF/,''));
  return v.trimStart().startsWith('{')?JSON.parse(v):json(v);
}
function evidence(spec,dir,at,expected){
  arg(!existsSync(dir),'Use a new output directory');
  const trace=[],frames=[];
  // Only diagnostic calls retain raw photon data. Reuse the first-contact
  // score but keep the full path for inspection after contact.
  const {result,run,events}=simulate(spec,{until:'end',onStep({index,pose,frame,outputs,score}){
    const {points,...risk}=outputs.baseline;
    trace.push({index,...pose,scored:score,sample:frame?.t??null,...risk});
    if(frame)frames.push({delivered:pose.t,frame});
  }});
  if(expected){
    const {id,values,steps,...cached}=expected;
    const {steps:allSteps,...full}=result;
    arg(isDeepStrictEqual(cached,full),'Replay differs from saved row #'+id);
  }
  at??=result.related??result.first??result.stop;
  arg(at<=run.poses.at(-1).t+1e-8,'Time outside recording');
  const chosen=frames.findLast(f=>f.delivered<=at+1e-8)??null;
  const cursor=trace.findLastIndex(p=>p.t<=at+1e-8);
  mkdirSync(dir,{recursive:true});
  const save=(f,v)=>writeFileSync(join(dir,f),v+'\n',{flag:'wx'});
  save('trial.json',JSON.stringify({...run,cursor}));
  save('trace.jsonl',trace.map(r=>JSON.stringify(r)).join('\n'));
  save('frame.json',JSON.stringify({at,chosen},(_,v)=>ArrayBuffer.isView(v)?Array.from(v):v));
  save('events.json',JSON.stringify({result,events},null,2));
  return {dir:resolve(dir),verified:expected?.id,at,delivered:chosen?.delivered??null,result,events};
}
async function main(){
  const {cmd,args,flags}=parse(process.argv.slice(2));
  const [file,other]=args;
  if(!cmd||['-h','--help','help'].includes(cmd)){console.log(help);return}
  if(cmd==='list')return out({version:VERSION,defaults,limits,sizes,courses:courses.map(({name,description},id)=>({id,name,description}))});
  if(cmd==='stream'){
    for await(const line of createInterface({input:process.stdin,crlfDelay:Infinity})){
      try{out({ok:true,result:simulate(JSON.parse(line)).result})}
      catch(e){out({ok:false,error:e.message})}
    }
    return;
  }
  if(cmd==='run'){
    arg(args.length<=1&&(!Object.hasOwn(flags,'at')||flags.out),'Usage: run [SPEC] [--out DIR --at SEC]');
    const spec=file?read(file):{};
    if(flags.out)return out(evidence(spec,flags.out,flags.at));
    return out(simulate(spec).result);
  }
  arg(file&&args.length<=2,help);
  if(cmd==='plan'){
    const {count,item,groupBy}=expand(read(file));
    return out({count,groupBy,first:item(1),last:item(count)});
  }
  if(cmd==='sweep'){
    arg(other,'Expected output directory');
    const {groups,...summary}=await sweep(read(file),other,flags);
    return out({...summary,groups:groups.length,path:resolve(other,'summary.json')});
  }
  if(cmd==='verify'){
    const info=json(join(file,'manifest.json'));
    arg(existsSync(join(file,'summary.json')),'Missing completed summary');
    // Never start an incomplete sweep in verification mode.
    let n=0;for(const row of scan(file,info))n++;
    arg(n===info.count,'Missing rows');
    const res=await sweep(info.plan,file,{resume:true,jobs:1});
    return out({verified:n,digest:res.digest});
  }
  if(cmd==='find'){
    let n=0;
    for(const row of scan(file)){
      if(other&&row.outcome!==other)continue;
      out(row);if(++n>=(flags.limit??10))break;
    }
    return;
  }
  if(cmd==='replay'){
    arg(other&&flags.out,'Expected DIR ID --out DIR');
    const {spec,row}=recall(file,Number(other));
    return out(evidence(spec,flags.out,flags.at,row));
  }
  throw Error(help);
}
main().catch(e=>{console.error(e.message);process.exitCode=1});
