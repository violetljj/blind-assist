// Offline diagnostic on the original paired thin rods. A target-near
// direct projection is neither a photon label nor an alarm. Interpolated
// supports can be valid even when neither endpoint passes this test.
import assert from 'node:assert/strict';
import {join} from 'node:path';
import {open,read} from '../sweep/pool.mjs';
import {playback} from './judge.mjs';

const key='main-all-far.arc.tile',delay=66,n=1152;
const EPS=1e-8;

function diagnose(entry,pair,opt,index){
  const [pos,neg]=pair;
  assert.equal(pair.length,2);
  assert.equal(entry.scenes.length,2);
  for(const [side,row] of pair.entries()){
    const scene=entry.scenes[side];
    // The score keeps the pair ID on both sides, the scene ID does not.
    assert.equal(row.id,index*2);
    assert.equal(scene.id,row.id+side);
    assert.equal(scene.group,'rod');
    assert.equal(row.group,scene.group);
    assert.equal(row.positive,side===0);
    assert.equal(scene.positive,row.positive);
    assert.equal(!!row.hit,row.positive);
    assert.equal(row.ambient,entry.unit.ambient);
    assert.equal(row.seed,entry.unit.seed);
  }
  // transport.mjs does not store the timestamp of the first primary
  // point. Rebuild it at the same delivery time as the compact window.
  const {point,stop,hit}=playback(entry.scenes[0],entry.records[0],opt,{delay});
  assert.equal(stop,pos.stop);
  assert.equal(hit.part,pos.hit);
  const {extra,alarms}=pos.views.fastTrim,control=neg.views.fastTrim.alarms;
  const before=t=>t!==null&&t<=stop-.8+EPS;
  const main=before(point),seen=main||before(extra.trim);
  const ever=point!==null||extra.trim!==null;
  const base=before(alarms.D.related),timely=before(alarms['trim.centre'].related);
  assert.equal(base,alarms.D.outcome==='timely');
  assert.equal(timely,alarms['trim.centre'].outcome==='timely');
  const baseFP=control.D.first!==null,fp=control['trim.centre'].first!==null;
  return {n:1,base,timely,gained:timely&&!base,lostTimely:base&&!timely,
    gainedWithoutMain:timely&&!base&&!main,baseFP,fp,addedFP:fp&&!baseFP,removedFP:baseFP&&!fp,
    mainPoint:main,anyPoint:seen,timelyWithoutPoint:timely&&!seen,
    earlyPointMiss:!timely&&seen,latePointMiss:!timely&&!seen&&ever,noPointMiss:!timely&&!ever};
}

export function weakLimit(root){
  const raw=join(root,'records',key),scores=join(root,'transport',key);
  const source=open(raw),results=open(scores);
  const {size,opt}=source.manifest.meta,{meta}=results.manifest;
  assert.equal(source.manifest.meta.key,key);
  assert.equal(meta.key,key);
  assert.equal(meta.source,source.run.digest);
  assert.equal(source.run.count,results.run.count);
  assert.deepEqual(meta.opt,opt);
  assert.deepEqual([opt.pitch,opt.hz,opt.exposure,opt.weak],[10,10,22,'tile']);
  assert.deepEqual(meta.clocks.fastTrim,[10,delay]);
  assert.deepEqual(meta.layouts.trim,{x:1,y:1,width:6,height:3,lo:16,bins:32});
  assert.ok(Number.isInteger(n/size));
  const all={},background={};
  for(let i=0;i<n/size;i++){
    const records=read(raw,i),pairs=read(scores,i);
    assert.equal(records.length,size);
    assert.equal(pairs.length,size);
    for(const [j,entry] of records.entries()){
      const counts=diagnose(entry,pairs[j],opt,i*size+j);
      for(const row of [all,background[entry.unit.ambient]??={}])
        for(const [k,x] of Object.entries(counts))row[k]=(row[k]??0)+Number(x);
    }
  }
  assert.equal(all.n,n);
  assert.equal(all.timely+all.earlyPointMiss+all.latePointMiss+all.noPointMiss,n);
  return {source:source.run.digest,transport:results.run.digest,delayMs:delay,all,background};
}
if(import.meta.main)console.log(JSON.stringify(weakLimit(process.argv[2])));
