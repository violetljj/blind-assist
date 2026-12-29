// Offline attribution for the frozen chest challenge. Distinguish "no
// compatible return", "no support point", "late" and "no association".
// No sensor re-render, policy tuning or use of truth inside a predictor.
import {join} from 'node:path';
import {isDeepStrictEqual} from 'node:util';
import {open,read} from './pool.mjs';
import {LEAD} from '../engine.mjs';
import {replay} from './evaluate.mjs';
import {course} from './stream.mjs';
import {diagnose} from './visibility.mjs';
import {supported} from './extract.mjs';
import {primary} from './choices.mjs';

function row(group){
  return {group,n:0,compatible:0,byContact:0,same:0,sameAtContact:0,point:0,ever:0,
    error:[],algorithms:{}};
}

function add(r,d){
  r.n++;
  for(const key of ['compatible','byContact','same','sameAtContact','point','ever'])r[key]+=+d[key];
  r.error.push(d.error);
  for(const [k,a] of Object.entries(d.algorithms)){
    const v=r.algorithms[k]??={timely:0,late:0,lost:0,unmatched:0,fp:0,both:0,
      negativeSeconds:0,negativeBursts:0,leads:[]};
    v.timely+=+a.timely;v.late+=+a.late;v.lost+=+a.lost;
    v.unmatched+=+a.unmatched;v.fp+=+a.fp;v.both+=+(a.timely&&!a.fp);
    v.negativeSeconds+=a.seconds;v.negativeBursts+=a.bursts;
    if(a.lead!==null)v.leads.push(a.lead);
  }
}
const describe=values=>{
  const a=values.slice().sort((a,b)=>a-b),n=a.length;
  return {n,mean:n?a.reduce((a,b)=>a+b,0)/n:null,
    q10:a[Math.floor((n-1)*.1)]??null,median:n?(a[(n-1)>>1]+a[n>>1])/2:null,
    q90:a[Math.floor((n-1)*.9)]??null};
};
function summary(r){
  r.speedErrorCmPerS=describe(r.error.map(Math.abs));
  r.signedErrorCmPerS=describe(r.error);
  delete r.error;
  for(const a of Object.values(r.algorithms))a.leads=describe(a.leads);
  return r;
}

// Confirm that the entire input history (including the *disturbed* attitude,
// ego-motion estimate, missing frames and deskew) really is identical.
function checkPrefix(obs,other,stop){
  if(!isDeepStrictEqual(obs.calibration,other.calibration))throw Error('Calibration mismatch');
  for(const [i,tick] of obs.ticks.entries()){
    if(tick.p.t>stop+1e-8)break;
    if(!isDeepStrictEqual(tick,other.ticks[i]))throw Error('Different inputs despite identical ranges');
  }
}

function explain(yes,no,profile,positive,negative){
  const track=course(yes.scene),{hit,stop,poses,boxes,cfg}=track;
  const a=diagnose(yes,no,true,track,profile);
  const b=a.level==='primary'&&!a.sameDepth?a:diagnose(yes,no,true,track,profile,0);
  const obs=replay(yes.scene,yes.record,primary);
  if(a.sameDepth){
    const other=replay(no.scene,no.record,primary);
    checkPrefix(obs,other,b.sameDepth?stop:stop-LEAD);
  }
  let last=0,point=false,ever=false;
  for(const {p,f} of obs.ticks){
    const early=p.t<=stop-LEAD+1e-8;
    if(early)last=p.rate-10;
    if(!f||ever)continue;
    const [dx,dy,ds]=obs.origins.get(f.t);
    if(f.points.some(([x,y,s])=>supported({x:x+dx,y:y+dy,s:s+ds},boxes)===hit.id)){
      point=early;ever=true;
    }
  }
  if(!last)throw Error('No deadline');
  // Above 185 cm/s the decision rate is capped. Recover the estimate
  // directly, rather than treating the (capped) buffer as a measurement.
  if(last===185){
    const plain=replay(yes.scene,yes.record,primary.replace('+buffer','+flow'));
    last=plain.ticks.findLast(t=>t.p.t<=stop-LEAD+1e-8).p.rate;
  }
  const algorithms={};
  for(const [k,x] of positive.entries()){
    if(x.mode!==primary)continue;
    const y=negative[k];
    if(x.name!==y.name||x.id!==yes.scene.id||y.id!==no.scene.id||x.stop!==stop||
       x.name in algorithms)throw Error('Mismatched observations');
    const timely=x.outcome==='timely',fp=y.first!==null,lost=x.related===null;
    if(x.name==='p1'&&(timely&&!point||!lost&&!ever))throw Error('Missing point support');
    if((x.name.endsWith('Q')?a.sameDepthSignal:a.sameDepth)&&timely&&!fp)throw Error('Inconsistent output for identical observations');
    algorithms[x.name]={timely,late:x.outcome==='late',lost,unmatched:x.outcome==='unmatched',
      fp,lead:x.lead,seconds:y.seconds,bursts:y.bursts};
  }
  const {rho,kind}=yes.record.unit;
  return {compatible:a.level==='primary',byContact:b.level==='primary',
    same:a.sameDepth,sameAtContact:b.sameDepth,point,ever,algorithms,
    lean:Math.abs(poses.at(-1).lean),part:hit.part,error:last-cfg.speed,
    speed:cfg.speed,rho,kind,family:yes.scene.family};
}

export function breakdown(root,stage='field'){
  if(!['field','head'].includes(stage))throw Error('Use field or head');
  const dir=join(root,'records',stage),record=open(dir),resultDir=join(root,'results',stage,'deploy');
  const {manifest,run}=open(resultDir);
  if(manifest.meta.source!==record.run.digest)throw Error('Changed data');
  const profile={...record.manifest.meta.profile,delay:33};
  const output=new Map();
  const study=(label,d)=>{
    if(!output.has(label))output.set(label,row(label));
    add(output.get(label),d);
  };
  for(let i=0;i<run.count;i++){
    const obs=read(dir,i),scores=read(resultDir,i);
    for(let j=0;j<obs.length;j+=2){
      const d=explain(obs[j],obs[j+1],profile,scores[j],scores[j+1]);
      study('total',d);
      study(d.compatible?'primary':d.byContact?'latePrimary':'noPrimary',d);
      study(d.point?'point':d.ever?'latePoint':'noPoint',d);
      if(d.same)study('same',d);
      if(d.sameAtContact)study('sameAtContact',d);
      study(d.rho<=.08?'rho<=.08':d.rho<=.25?'rho(.08,.25]':'rho>.25',d);
      study(d.speed<100?'slow':d.speed<=135?'mid':'fast',d);
      study(d.part==='head'?d.lean>=4?'lean>=4':d.lean>0?'lean<4':'noLean':'other',d);
      study('family:'+d.family,d);
      study('gait:'+d.kind,d);
    }
  }
  if(output.get('total').n*2!==manifest.meta.trials)throw Error('Incomplete analysis');
  return {stage,mode:primary,digest:run.digest,rows:[...output.values()].map(summary)};
}

if(import.meta.main)console.log(JSON.stringify(breakdown(...process.argv.slice(2))));
