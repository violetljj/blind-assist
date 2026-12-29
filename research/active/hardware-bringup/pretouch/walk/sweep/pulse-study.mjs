// Research only. Keep the alarm unchanged. Score just the pulse *starts*
// separately, with the same target support, clock, and first-contact judge.
import {join} from 'node:path';
import {open,read} from './pool.mjs';
import {context} from './run.mjs';
import {primary} from './choices.mjs';
import {recipe} from './recipe.mjs';
import {replay} from './evaluate.mjs';
import {predictor} from './online.mjs';
import {fastPoint} from './ribbon.mjs';
import {score} from '../occupancy/harness.mjs';
import {THRESHOLD,LEAD} from '../engine.mjs';
import {worldPolicies} from './blind-body.mjs';
import {styles,pulser,width,period,spacing} from './pulses.mjs';
import {agreement,deltaCounts} from './precision.mjs';

function emitAll(item,makers,prior,drift){
  const obs=replay(item.scene,item.record,primary);
  const methods={},starts={};
  for(const [name,make] of Object.entries(makers)){
    const step=make(obs.calibration);
    let stamp,v;
    methods[name]=()=> (p,f)=>{
      if(stamp!==p){v=step(p,f);stamp=p}
      return v;
    };
    for(const style of styles){
      const key=name+'-'+style,emit=pulser(style);
      const times=starts[key]=[];
      methods[key]=()=>p=>{
        if(stamp!==p)throw Error('Unexpected policy order');
        const out=emit(p.t,v);
        if(out.source)times.push(p.t);
        return out;
      };
    }
  }
  // Independent judge only. If the first alert must start immediately, a
  // second onset cannot precede first+spacing. An oracle can skip *all*
  // other intervening pulses. Do not expose this bound to any scheduler.
  const potential={};
  const scored=score(obs,worldPolicies(obs,methods),(name,v)=>{
    if(!obs.hit||!Object.hasOwn(makers,name)||v.risk<THRESHOLD)return;
    const a=potential[name]??={first:v.t,timely:false,related:false};
    if(v.id!==obs.hit.id||v.t!==a.first&&v.t<a.first+spacing-1e-8)return;
    a.related=true;
    if(v.t<=obs.stop-LEAD+1e-8)a.timely=true;
  });
  const out=Object.fromEntries(scored.map(r=>[r.name,r]));
  for(const [name,times] of Object.entries(starts)){
    const r=out[name];
    if(times.length!==r.bursts)throw Error('Ambiguous onset count');
    r.seconds=times.reduce((sum,t)=>sum+Math.min(width,Math.max(0,r.stop-t)),0);
  }
  const baseline=prior.filter(x=>x.mode===primary&&Object.hasOwn(makers,x.name));
  if(!agreement(baseline.map(x=>out[x.name]),baseline,drift)||baseline.length!==Object.keys(makers).length)
    throw Error('Raw score changed');
  for(const [name,a] of Object.entries(potential))out[name].bound=a;
  return out;
}

function counter(){
  return {n:0,timely:0,lost:0,first:0,fp:0,negativeBursts:0,negativeSeconds:0,
    positiveBursts:0,positiveSeconds:0,lostTimely:0,newLoss:0,
    ceilingTimely:0,minLost:0,afterOther:0,retainedAfterOther:0,afterPlate:0,retainedAfterPlate:0};
}

function add(group,positive,negative){
  for(const [key,a] of Object.entries(positive)){
    const method=key.split('-')[0],base=positive[method],b=negative[key],n=negative[method];
    if(a.first!==base.first||b.first!==n.first||a.firstId!==base.firstId||b.firstId!==n.firstId)
      throw Error('Changed first alert');
    if(a.related!==null&&(base.related===null||a.related<base.related))throw Error('Invented a warning');
    const out=group[key]??=counter(),good=a.outcome==='timely',initial=base.outcome==='timely';
    out.n++;
    out.ceilingTimely+=+!!base.bound?.timely;out.minLost+=+!base.bound?.related;
    if(key!==method&&(good&&!base.bound?.timely||a.related!==null&&!base.bound?.related))
      throw Error('Exceeded physical onset bound');
    out.timely+=+good;out.lost+=+(a.related===null);out.first+=+(good&&a.first===a.related);
    out.fp+=+(b.first!==null);
    out.negativeBursts+=b.bursts;out.negativeSeconds+=b.seconds;
    out.positiveBursts+=a.bursts;out.positiveSeconds+=a.seconds;
    out.lostTimely+=+(initial&&!good);out.newLoss+=+(a.related===null&&base.related!==null);
    if(initial&&base.firstId!==null&&base.firstId!=='target'){
      out.afterOther++;out.retainedAfterOther+=+good;
      if(base.firstId==='near'){
        out.afterPlate++;out.retainedAfterPlate+=+good;
      }
    }
  }
}

export function pulseStudy(root,stage){
  if(!['field','four','shoulder'].includes(stage))throw Error('Use a chest arm run');
  const source=join(root,'records',stage),results=join(root,'results',stage,'arm');
  const {manifest,run}=open(results);
  if(manifest.meta.source!==open(source).run.digest)throw Error('Wrong acquisition');
  const design=recipe('arm',stage);
  const {branches}=context(root,{...design,branches:design.branches.filter(b=>b.name==='db')});
  const model=branches[0].model;
  const makers={p1:fastPoint,R:cfg=>predictor(cfg),liveD:cfg=>predictor(cfg,model),
    armD:cfg=>predictor(cfg,model,{shoulders:true})};
  const total={},byFamily={},drift=deltaCounts();
  for(let i=0;i<run.count;i++){
    const data=read(source,i),saved=read(results,i);
    for(let j=0;j<data.length;j+=2){
      const positive=emitAll(data[j],makers,saved[j],drift);
      const negative=emitAll(data[j+1],makers,saved[j+1],drift);
      add(total,positive,negative);
      add(byFamily[data[j].scene.family]??={},positive,negative);
    }
  }
  if(total.p1.n*2!==manifest.meta.trials)throw Error('Missing trials');
  return {stage,digest:run.digest,width,period,spacing,drift,total,byFamily};
}
if(import.meta.main)console.log(JSON.stringify(pulseStudy(...process.argv.slice(2))));
