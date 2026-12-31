// Read-only panel for the recorded study. Rebuild the group reports,
// compare overlapping arms on each trial and bootstrap matched pairs.
import assert from 'node:assert/strict';
import {join} from 'node:path';
import {json,open,read,versions} from '../sweep/pool.mjs';
import {compare} from '../filament/report.mjs';
import {load,partition,paired} from './results.mjs';
import {summarize} from './observer.mjs';

const byGroup=(data,name)=>data.rows.filter(([x])=>x.group===name);
const identity=x=>[x.id,x.seed,x.positive,x.group,x.family,x.stop,x.hit];
function same(subset,all,keys,view='run'){
  const ref=new Map(all.rows.map(p=>[p[0].id,p]));
  let n=0;
  for(const pair of subset.rows){
    const other=ref.get(pair[0].id);
    assert.equal(other.length,pair.length);
    for(const [i,x] of pair.entries()){
      const y=other[i];
      assert.deepEqual(identity(x),identity(y));
      for(const [a,b] of Object.entries(keys)){
        assert.ok(Object.hasOwn(x.views.run.alarms,a));
        assert.deepEqual(x.views.run.alarms[a],y.views[view].alarms[b]);
        if(x.onset&&y.onset)assert.equal(x.onset[a],y.onset[b]);
        n++;
      }
    }
  }
  return n;
}
function compact(diff){
  const {timely,fp,lost,both,common}=diff;
  return {timely,fp,lost,both,common};
}
function evidence(root){
  const dir=join(root,'observer'),{meta}=open(dir,false).manifest;
  const saved=json(join(root,'observer.json')).groups;
  const all=meta.blocks.flatMap((block,i)=>read(dir,i).map((x,j)=>{
    assert.equal(x.id,2*(block*16+j));
    return x;
  }));
  const out={};
  for(const [group,data] of Map.groupBy(all,x=>x.group)){
    const fast=data.filter(x=>x.speed>=135);
    assert.equal(data.length,576);
    for(const n of [1,2,3,4,Infinity])assert.deepEqual(summarize(data,n),saved[group][n]);
    assert.deepEqual(summarize(fast,Infinity),saved[group].fast);
    for(const [tag,items] of [[group,data],[group+'Fast',fast]]){
      // These are mean differences under the privileged hypotheses,
      // never estimates derived from the arriving sensor stream.
      const separated=[0,0,0,0],powers=[0,0,0,0],cumulative={};
      for(const {results} of items){
        separated[Math.min(3,results.filter(x=>x.power>0).length)]++;
        powers[Math.min(3,results.filter(x=>x.power>=1).length)]++;
        for(const n of [1,2,3,4,Infinity]){
          const sum=results.slice(-n).reduce((p,z)=>p+z.power,0);
          cumulative[n]=(cumulative[n]??0)+Number(sum>=1);
        }
      }
      out[tag]={n:items.length,separated,powers,cumulative};
    }
  }
  return out;
}
function compareTags(tags,heads){
  const {plus,minus,range,common}=compare(tags,'run/tags~trim',heads,'run/limited~trim');
  const out={common};
  for(const k of ['timely','fp','lost','both'])out[k]=[plus[k],minus[k],...range[k]];
  return out;
}
function examples(rod){
  const rescues=[],losses=[],extraFP=[],late=[],newlySeen=[],gains=[];
  for(const [x,y] of rod){
    const id=x.id/2,a=x.views.run.alarms,b=y.views.run.alarms;
    if(a.trim.related!==null&&a.three.related!==null)gains.push(a.three.lead-a.trim.lead);
    const timely=k=>a[k].outcome==='timely';
    if(timely('three')&&!timely('two'))rescues.push(id);
    if(timely('one')&&!timely('three'))losses.push(id);
    if(b.trim.first===null&&b.three.first!==null)extraFP.push(id);
    if(timely('three')&&!timely('trim'))(a.trim.related===null?newlySeen:late).push(id);
  }
  gains.sort((a,b)=>a-b);
  const earlier=gains.filter(x=>x>1e-8);
  const median=x=>x.length?(x[x.length>>1]+x[(x.length-1)>>1])*.5:null;
  const seconds={common:gains.length,median:median(gains),
    earlier:earlier.length,medianEarlier:median(earlier)};
  return {rescues,losses,extraFP,late,newlySeen,seconds};
}
export function audit(root,old=join(root,'..','filament-20261230')){
  const ledger={},runs={},inputs={};
  function scan(name,path){
    const {manifest,run}=open(path);
    assert.deepEqual(versions(Object.keys(manifest.sources)),manifest.sources);
    assert.equal(run.hashes.length,run.count);
    ledger[name]={digest:run.digest,head:run.head,blocks:run.count,jobs:run.jobs,
      wallMs:run.wallMs,cpuUs:run.cpu.user+run.cpu.system};
    return {meta:manifest.meta,digest:run.digest};
  }
  for(const k of ['fresh','dense','calibration'])inputs[k]=scan(k,join(root,'records',k));
  for(const [k,name] of Object.entries({dev:'main-all-far.arc.tile',dim:'main-all-near.arc.tile',
    wire:'main-wire-far.audit.tile'})){
    inputs[k]=open(join(old,'records',name)).run;
  }
  for(const [source,names] of Object.entries({
    dev:'frames screen geometry tips selected heads contours posture',dim:'selected',wire:'selected',
    fresh:'selected together recheck diagnostic',dense:'selected'})){
    const batch=runs[source]={};
    for(const name of names.split(' ')){
      const data=load(root,source,name),path=join(root,source,name);
      const {meta,digest,rows}=data;
      assert.equal(meta.input,inputs[source].digest);
      const {run}=open(path,false);
      ledger[source+'/'+name]={digest,head:run.head,blocks:run.count,jobs:run.jobs,
        wallMs:run.wallMs,cpuUs:run.cpu.user+run.cpu.system};
      const saved=json(join(root,source+'-'+name+'.json'));
      assert.deepEqual(saved,{meta,digest,groups:partition(rows,x=>x.group)});
      batch[name]=data;
    }
  }
  for(const name of ['sanity','observer','rail','dev/bias','calibration/bias']){
    const {meta,digest}=scan(name,join(root,name));
    const source=name==='rail'?'dev':name.includes('/')?meta.source:'fresh';
    assert.equal(meta.input??meta.source,inputs[source].digest);
    assert.equal(digest,json(join(root,name.replace('/','-')+'.json')).digest);
  }
  const {dev,fresh}=runs,prior=join(old,'dropouts'),parent=open(prior);
  assert.equal(parent.manifest.meta.source,inputs.dev.digest);
  const tags={rows:Array.from({length:parent.run.count},(_,i)=>read(prior,i)).flat()};
  const overlap={
    previous:same(dev.heads,tags,{'tags~trim':'roomFade~plus','fused~trim':'fused~plus'},'trim'),
    camera:same(dev.heads,dev.contours,{'outline~trim':'outline~trim','outlineHard~trim':'poor~trim'}),
    start:same(dev.posture,dev.contours,{'room_cm~trim':'outline~trim','startL_cm~trim':'startL~trim',
      'startR_cm~trim':'startR~trim','railL_cm~trim':'left~trim','railR_cm~trim':'right~trim'}),
    temporal:same(dev.frames,dev.screen,{t3:'t3'}),
    selection:same(dev.selected,dev.tips,{three:'strong',inward:'inward',open:'open'}),
    fresh:same(fresh.selected,fresh.together,{trim:'trim',three:'three'}),
    diagnostic:same(fresh.diagnostic,fresh.together,{trim:'trim',three:'three'}),
    heads:same(fresh.recheck,fresh.together,{trim:'trim','imu~trim':'imu~trim','outline~trim':'outline~trim'})
  };
  const rod=byGroup(fresh.selected,'rod'),edge=byGroup(fresh.together,'edge');
  const delta={
    rods:compact(paired(rod,'trim','three')),history:compact(paired(rod,'one','three')),
    third:compact(paired(rod,'two','three')),fourth:compact(paired(rod,'three','four')),
    head:compact(paired(edge,'trim','limited~trim')),
    tags:compareTags(byGroup(fresh.recheck,'edge'),edge)
  };
  for(const g of ['rod','mix','edge','cross'])
    delta['both_'+g]=compact(paired(byGroup(fresh.together,g),'trim','limited~three'));
  return {ledger,overlap,delta,examples:examples(rod),evidence:evidence(root)};
}
if(import.meta.main)console.log(JSON.stringify(audit(...process.argv.slice(2))));
