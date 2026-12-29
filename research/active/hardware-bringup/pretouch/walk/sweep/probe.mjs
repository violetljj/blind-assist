// One JSON request per line. No scene or labels are ever sent to a policy.
// Custom runs need no files. A batch can be inspected in O(1) blocks / pair.
import {readFileSync} from 'node:fs';
import {join} from 'node:path';
import {createInterface} from 'node:readline';
import {isDeepStrictEqual} from 'node:util';
import {agreement,deltaCounts} from './precision.mjs';
import {recipe} from './recipe.mjs';
import {block,open,hash,decode} from './pool.mjs';
import {capture,course} from './stream.mjs';
import {compare,replay,operatingModes} from './evaluate.mjs';
import {context} from './run.mjs';
import {wearable,primary} from './choices.mjs';
import {profiles} from './acquisition.mjs';
import {counterfactual,identical} from './invisible.mjs';

function check(ok,message){
  if(!ok)throw Error(message);
}
function keys(obj,allowed){
  check(obj&&typeof obj==='object'&&!Array.isArray(obj),'Expected an object');
  for(const k of Object.keys(obj))check(allowed.includes(k),'Unknown option '+k);
}

function fresh({spec,kind='walk',wearSeed=73,offset=0,mount='chest'}){
  check(['chest','forehead','glance'].includes(mount),'Unknown mount');
  check(Number.isInteger(wearSeed)&&Number.isFinite(offset)&&Math.abs(offset)<=15,'Invalid pose');
  const scene={spec,group:'probe',family:'custom'},track=course(scene);
  const {ambient,seed,exposure,delay}=track.cfg;
  check(exposure===15&&delay===100,'Use mode for latency; probe uses four fixed 12 ms slots');
  const profile=mount==='chest'?profiles.field:mount==='glance'?profiles.glance:profiles.head;
  const record=capture(scene,{id:0,ambient,seed,wearSeed,kind,offset},true,profile);
  return {scene,record};
}

function batch(dir){
  const {run,manifest}=open(dir,false);
  check(run.hashes.length===manifest.count&&run.digest===hash(run.hashes.join('')),'Broken manifest');
  return {
    ...manifest.meta,digest:run.digest,
    get(i){
      const bytes=readFileSync(block(dir,i));
      check(hash(bytes)===run.hashes[i],'Broken block '+i);
      return decode(bytes);
    }
  };
}

function ledger(root,stage,tag){
  check(root,'Specify an artifact directory to load a recorded pair');
  for(const label of [stage,tag])check(typeof label==='string'&&/^[a-zA-Z0-9_-]+$/.test(label),'Bad dataset');
  const raw=batch(join(root,'records',stage)),scores=batch(join(root,'results',stage,tag));
  check(scores.source===raw.digest&&scores.trials===raw.trials&&raw.size%2===0&&
    stage===raw.stage&&stage===scores.stage&&scores.name===tag,'Wrong source');
  return {raw,scores};
}

// Scan only score blocks, never the physics stream. Pair numbers are global
// condition indices (not scene IDs). Set after to the last returned number.
function find({raw,scores},{yes={},no={},family,kind,limit=5,after=-1,mode}){
  keys(yes,scores.names);keys(no,scores.names);
  check(Number.isInteger(limit)&&limit>=1&&limit<=100&&Number.isInteger(after)&&after>=-1,'Bad page');
  const matches=(rows,filters,m)=>Object.entries(filters).every(([method,category])=>
    rows.some(r=>r.name===method&&r.mode===m&&r.outcome===category));
  const found=[];
  for(let i=Math.floor(2*(after+1)/raw.size);i*raw.size<raw.trials;i++){
    const out=scores.get(i);
    for(let j=0;j<out.length;j+=2){
      const pair=(i*raw.size+j)/2,a=out[j],b=out[j+1],r=a[0];
      if(pair<=after||family&&family!==r.family||kind&&kind!==r.kind)continue;
      const view=mode??r.mode;
      if(!a.some(v=>v.mode===view)||!matches(a,yes,view)||!matches(b,no,view))continue;
      found.push({pair,mode:view,kind:r.kind,family:r.family,hit:r.hit,id:r.id});
      if(found.length===limit)return found;
    }
  }
  return found;
}

function inspect(item,ctx,options,stored){
  const {scene,record}=item,{stop,hit}=course(scene);
  const {mode=operatingModes(record.unit,ctx.view)[0],trace,frames}=options;
  if(stored)check(operatingModes(record.unit,ctx.view).includes(mode),'Mode not in batch');
  if(trace)check(ctx.names.includes(trace),'Unknown trace method');
  const events=[];
  const actual=compare(item,mode,ctx,trace?(name,v)=>{
    if(name===trace)events.push(v);
  }:null);
  const peakDrift=deltaCounts();
  if(stored){
    const saved=stored.filter(v=>v.mode===mode);
    check(agreement(actual,saved,peakDrift),'Replay no longer matches stored scores');
  }
  const methods={};
  for(const row of actual){
    const {name,outcome,first,firstId,related,lead,held,bursts,part,peak,seconds}=row;
    methods[name]={outcome,first,firstId,related,lead,held,bursts,part,peak,seconds};
  }
  const summary={mode,stop,hit,delivered:actual[0].frames,valid:actual[0].valid,methods};
  if(stored)summary.peakDrift=peakDrift;
  if(trace)summary.trace={name:trace,ticks:events};
  if(frames){
    // Export exactly the delivered inputs, not ground-truth frame poses.
    const {calibration,ticks}=replay(scene,record,mode,frames==='signal');
    summary.inputs={calibration,ticks};
  }
  return summary;
}

export function createProbe(root){
  const cached=new Map();
  return options=>{
    const {stage,tag='deploy',pair}=options;
    const common=['mode','trace','frames'];
    check([undefined,true,false,'signal'].includes(options.frames),'Bad frames option');
    if(stage===undefined){
      keys(options,[...common,'spec','mount','kind','offset','wearSeed','arm']);
      check(options.arm===undefined||typeof options.arm==='boolean','Bad arm option');
      check(options.spec,'Missing spec');
      const item=fresh(options),head=!!item.record.profile.head;
      check(!head||!options.arm,'Chest-only arm comparison');
      const key=head?'head':options.arm?'arm':'chest';
      if(!cached.has(key)){
        const design=options.arm?recipe('arm','field'):wearable([primary],head);
        if(!root)design.branches=design.branches.slice(0,1);
        cached.set(key,context(root,design));
      }
      return inspect(item,cached.get(key),options);
    }
    const dataset=ledger(root,stage,tag),{raw,scores}=dataset;
    if(options.find!==undefined){
      keys(options,['stage','tag','find']);
      keys(options.find,['mode','kind','family','yes','no','limit','after']);
      return find(dataset,options.find);
    }
    keys(options,[...common,'stage','tag','pair','counterfactual']);
    check(Number.isInteger(pair)&&pair>=0&&pair*2<raw.trials,'Invalid pair number');
    const i=Math.floor(pair*2/raw.size),j=pair*2%raw.size;
    const inputs=raw.get(i),targets=scores.get(i),ctx=context(root,scores.design);
    check(isDeepStrictEqual(ctx.branches.map(b=>b.sha256),scores.sources),'Wrong model');
    const report={stage,tag,pair,verified:true,digest:scores.digest,
      family:inputs[j].scene.family,unit:inputs[j].record.unit};
    for(const [k,key] of ['yes','no'].entries()){
      const item=inputs[j+k];
      check(item.scene.positive===(k===0),'Bad pair');
      report[key]={spec:item.scene.spec,...inspect(item,ctx,options,targets[j+k])};
    }
    if(options.counterfactual){
      check(['field','head'].includes(stage)&&report.yes.mode===primary,'Use the primary wearable view');
      const alt=counterfactual(inputs[j].scene,stage==='head');
      report.alternate=alt?{originalCm:alt.original,modifiedCm:alt.offset,
        sameTicks:identical(inputs[j],alt),noContactThrough:alt.end}:null;
    }
    return report;
  };
}

if(import.meta.main){
  const probe=createProbe(process.argv[2]);
  for await(const line of createInterface({input:process.stdin,crlfDelay:Infinity})){
    if(!line.trim())continue;
    try{
      const result=probe(JSON.parse(line.replace(/^\uFEFF/,'')));
      console.log(JSON.stringify({ok:true,result}));
    }catch(e){console.log(JSON.stringify({ok:false,error:e.message}))}
  }
}
