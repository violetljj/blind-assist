// Read-only replay of the two published rod policies. Attribution, witness
// checks and the stricter scores are offline; none enter either predictor.
import assert from 'node:assert/strict';
import {join} from 'node:path';
import {LEAD,THRESHOLD} from '../engine.mjs';
import {open,read,hash} from '../sweep/pool.mjs';
import {loadModel} from './scores.mjs';
import {playback,protect,trim} from './judge.mjs';
import {positions} from './supplement.mjs';
import {bandReader} from './weak.mjs';
import {validate} from './shoot.mjs';

const key='main-all-far.arc.tile',tag='port',names=['D','window.centre'];
const EPS=1e-8,HOLD=.2,DELAY=.033,BAND=8,CM=1e-6;
const same=(a,b)=>a.every((x,i)=>Math.abs(x-b[i])<=CM);

// Match the actual zone or a segment between two adjacent primary zones.
// Use all three coordinates, including for exactly vertical segments.
// The 8 cm forward separation is the limit in sweep/surfaces.mjs.
export function witness(event,frames,added=false){
  const {source:q,t,captured}=event,f=frames.get(captured);
  assert.ok(f&&f.arrival<=t+EPS&&captured+DELAY<=f.arrival+EPS,'Undelivered support');
  assert.ok(q?.length===3&&q.every(Number.isFinite),'Invalid source');
  const list=added?f.weak:f.main;
  const z=list.findIndex(a=>a&&same(a,q));
  if(z>=0)return {kind:added?'weak':'primary',zones:[z]};
  if(!added)for(const [i,a] of list.entries()){
    if(!a)continue;
    for(const j of [i+1,i+8]){
      const b=list[j];
      if(!b||j===i+1&&i%8===7||Math.abs(a[2]-b[2])>BAND+EPS)continue;
      const d=b.map((v,k)=>v-a[k]);
      const dot=v=>d.reduce((s,x,k)=>s+x*v[k],0);
      const u=dot(q.map((v,k)=>v-a[k]))/dot(d);
      if(u>0&&u<1&&same(a.map((v,k)=>v+u*d[k]),q))
        return {kind:'interpolated',zones:[i,j],fraction:u};
    }
  }
  throw Error('No measured witness for '+(added?'weak':'primary')+' at '+t);
}

// Each request lasts until the next clock, at most until the actual stop.
// In direct-only scoring, silence interpolated ticks in this SAME trace.
// No model re-fit, alternate ranking, timing change or new sensor input.
export function episode(events,stop,positive,directOnly=false){
  let first=null,related=null,start=null,initial=0,held=0,bursts=0,seconds=0,on=false;
  for(const [i,e] of events.entries()){
    const t=e.t,end=events[i+1]?.t??stop;
    const active=e.risk>=THRESHOLD&&(!directOnly||e.kind!=='interpolated');
    if(active){
      first??=t;
      seconds+=end-t;
      if(!on)bursts++;
    }
    on=active;
    if(active&&positive&&e.id==='target'){
      related??=t;
      start??=t;
      if(first===start)initial=end-start;
      if(start<=stop-LEAD+EPS)held=Math.max(held,end-start);
    }else start=null;
  }
  const timely=related!==null&&related<=stop-LEAD+EPS;
  const correctFirst=timely&&first===related;
  return {first,related,seconds,bursts,held,initial,timely,correctFirst,
    anyHeld:held>=HOLD-EPS,firstAndAnyHeld:correctFirst&&held>=HOLD-EPS,
    strictFirst:correctFirst&&initial>=HOLD-EPS};
}

function framesFor(obs,record,opt){
  const frames=new Map(),decode=bandReader(validate(opt));
  let i=0;
  for(const {p,f} of obs.ticks){
    if(!f)continue;
    const {raw}=record.frames[i++];
    assert.equal(f.t,raw.t);
    assert.ok(!frames.has(f.t)&&f.t+DELAY<=p.t+EPS&&p.t-f.t-DELAY<1/60+EPS);
    const {depth,ambient,t,band:counts}=raw,window=decode({depth,ambient,t,counts});
    assert.deepEqual(window,raw.weak.window,'Stored weak peaks differ from received band');
    const offset=obs.origins.get(t),world=q=>q.map((v,k)=>v+offset[k]);
    const main=Array(64),weak=Array(64);
    let n=0;
    for(let z=0;z<64;z++)if(depth[z])main[z]=world(f.points[n++]);
    assert.equal(n,f.points.length);
    for(const {z,source} of positions(f,window))weak[z]=world(source);
    frames.set(t,{arrival:p.t,main,weak});
  }
  return frames;
}

const counts=()=>({timely:0,fp:0,lost:0,correctFirst:0,anyHeld:0,firstAndAnyHeld:0,strictFirst:0});
function result(){
  return {published:counts(),directOnly:counts(),firstTimelyInterpolated:0,
    onlyTimelyViaInterpolation:0,ticks:{active:0,primary:0,interpolated:0,weak:0,
      atDelivery:0,later:0},examples:{}};
}
function summarize(out,events,row,scene){
  const saved=row.views.main.alarms;
  const {positive,stop}=row;
  const first=[];
  for(const name of names){
    const list=events[name],r=out.methods[name],v=saved[name];
    const x=episode(list,stop,positive),y=episode(list,stop,positive,true);
    for(const field of ['first','related','seconds','bursts','held'])assert.equal(x[field],v[field]);
    assert.equal(x.timely,v.outcome==='timely');
    for(const [t,m] of [[x,r.published],[y,r.directOnly]]){
      if(positive){
        for(const field of ['timely','correctFirst','anyHeld','firstAndAnyHeld','strictFirst'])
          m[field]+=+t[field];
        m.lost+=+(t.related===null);
      }else m.fp+=+(t.first!==null);
    }
    if(!positive){
      if(x.first!==null&&y.first===null)r.examples.onlyInterpolatedFP??={
        id:scene.id,stop,support:list.find(e=>e.t===x.first)};
      continue;
    }
    first.push(x);
    const details={id:scene.id,stop,first:x.first,initial:x.initial,longestTimely:x.held};
    if(x.firstAndAnyHeld&&!x.strictFirst)r.examples.shortFirst??=details;
    if(x.timely&&x.related!==y.related){
      r.firstTimelyInterpolated++;
      if(!y.timely)r.onlyTimelyViaInterpolation++;
      const key=y.timely?'laterDirect':'lostTimely';
      r.examples[key]??={...details,firstCorrect:x.related,firstDirectCorrect:y.related,
        support:list.find(e=>e.t===x.related)};
    }
  }
  if(positive){
    const [a,b]=first;
    if(a.strictFirst!==b.strictFirst){
      if(b.strictFirst)out.strictChanges.gained++;
      else{
        out.strictChanges.lost++;
        out.strictChanges.exampleLoss??={id:scene.id,stop,main:a,withWindow:b};
      }
    }
  }
}

function replay(entry,side,row,opt,model,out){
  const scene=entry.scenes[side],record=entry.records[side],obs=playback(scene,record,opt);
  const {views,...meta}=row;
  assert.deepEqual(meta,{...trim(entry),positive:side===0,hit:obs.hit?.part??null,stop:obs.stop});
  assert.equal(scene.positive,row.positive);
  const events=Object.fromEntries(names.map(n=>[n,[]]));
  const {alarms,points}=protect(obs,record,model,opt.hz,['window'],
    [{key:'',variants:names}],(n,v)=>events[n].push(v));
  for(const k of ['point','echo','any'])assert.equal(obs[k],views.main[k]);
  assert.equal(points.window,views.main.extra.window);
  for(const n of names){
    assert.deepEqual(alarms[n],views.main.alarms[n],n+' mismatch on scene '+scene.id);
    assert.equal(events[n].length,obs.ticks.length);
    out.matchedScores++;
  }
  const frames=framesFor(obs,record,opt);
  out.deliveredFrames+=frames.size;
  out.clocks+=obs.ticks.length;
  for(const [i,a] of events.D.entries()){
    const b=events[names[1]][i];
    assert.equal(a.t,b.t);
    if(a.risk>=THRESHOLD)assert.deepEqual(a,b,'An active main decision changed');
    for(const n of names){
      const e=events[n][i];
      if(e.risk<THRESHOLD)continue;
      const added=a.risk<THRESHOLD,r=out.methods[n],s=r.ticks;
      const proof=witness(e,frames,added);
      Object.assign(e,proof,{arrival:frames.get(e.captured).arrival});
      s.active++;s[proof.kind]++;
      s[e.t===e.arrival?'atDelivery':'later']++;
      if(added&&row.positive&&e.id==='target'&&e.t<=row.stop-LEAD+EPS)
        r.examples.weak??={id:scene.id,stop:row.stop,support:e};
    }
  }
  summarize(out,events,row,scene);
}

export function onset(root){
  const records=join(root,'records',key),scores=join(root,'scores',key,tag);
  const src=open(records),dst=open(scores),{opt}=src.manifest.meta,meta=dst.manifest.meta;
  const model=loadModel(join(root,'..','sweep-20261230'));
  assert.equal(src.manifest.meta.key,key);
  assert.equal(meta.key,key);assert.equal(meta.tag,tag);
  assert.equal(meta.source,src.run.digest);
  assert.equal(meta.db,hash(JSON.stringify(model)));
  assert.deepEqual(opt,meta.opt);
  assert.equal(src.run.count,dst.run.count);
  const out={key,tag,group:'rod',opt,digests:{records:src.run.digest,scores:dst.run.digest,model:meta.db},
    rules:{threshold:THRESHOLD,lead:LEAD,hold:HOLD,delay:DELAY,bandCm:BAND,toleranceCm:CM,
      strictFirst:'First active tick is correct and timely, then continuously correct for hold seconds.',
      firstAndAnyHeld:'First active tick is correct and timely. Any timely run meets hold.',
      interpolated:'Source lies between adjacent same-frame primary zones within bandCm along forward axis.',
      directOnly:'Silence interpolated ticks in the published trace without re-ranking.',
      fp:'Any active tick on the entire negative trip.'},
    pairs:0,clocks:0,deliveredFrames:0,matchedScores:0,strictChanges:{gained:0,lost:0},
    methods:Object.fromEntries(names.map(n=>[n,result()]))};
  const seen=new Set();
  for(let i=0;i<src.run.count;i++){
    const block=read(scores,i);
    if(!block.some(([x])=>x.group==='rod'))continue;
    const data=read(records,i);
    assert.equal(data.length,block.length);
    for(const [j,pair] of block.entries()){
      if(pair[0].group!=='rod')continue;
      assert.ok(!seen.has(pair[0].id)&&pair.length===2&&data[j].records.length===2);
      seen.add(pair[0].id);
      for(const [k,row] of pair.entries())replay(data[j],k,row,opt,model,out);
      out.pairs++;
    }
  }
  assert.equal(out.pairs,1152);
  assert.equal(out.matchedScores,out.pairs*2*names.length);
  assert.equal(out.methods[names[1]].published.strictFirst-out.methods.D.published.strictFirst,
    out.strictChanges.gained-out.strictChanges.lost);
  for(const {ticks:t} of Object.values(out.methods)){
    assert.equal(t.active,t.atDelivery+t.later);
    assert.equal(t.active,t.primary+t.interpolated+t.weak);
  }
  return {...out,allActiveTraced:true};
}
if(import.meta.main)console.log(JSON.stringify(onset(process.argv[2]),null,2));
