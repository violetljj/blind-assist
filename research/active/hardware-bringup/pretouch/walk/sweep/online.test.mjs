import {test} from 'node:test';
import assert from 'node:assert/strict';
import {fresh} from '../occupancy/fresh.mjs';
import {schema} from './surfaces.mjs';
import {capture} from './stream.mjs';
import {profiles} from './acquisition.mjs';
import {replay} from './evaluate.mjs';
import {pointLane,spatialLane,predictor,setting} from './online.mjs';
import {pipeline,recheck,guarded} from './dispatch.mjs';
import {DEPTH,SIGNAL} from './choices.mjs';

const scene=fresh[10];
const unit={kind:'walk',wearSeed:5,offset:-2,seed:5,rho:.60,ambient:4};
const {fields,extras}=schema(true);
function model(quality){
  return {edge:true,quality,names:quality?fields.concat(extras):fields,trees:[[14,-.1,1.2,.6]]};
}

test('independent point and spatial lanes exactly reproduce the fault bench at the same lag',()=>{
  for(const quality of [false,true]){
    const record=capture(scene,unit,true,profiles.four);
    const {ticks,calibration:cfg}=replay(scene,record,'body:near60/straight@33+sync',quality);
    const fit=model(quality),params=setting(cfg,quality);
    for(const lag of [0,1,4,8,-1]){
      const front=pointLane(cfg,params),slow=spatialLane(cfg,fit,params);
      const events=[],ref=pipeline(cfg,fit,quality?SIGNAL:DEPTH);
      for(const {p,f} of ticks){
        if(lag>0&&events.length>=lag)assert.ok(front.receive(events.at(-lag),p.t));
        const fast=front.begin(p,f);
        events.push(slow(p,f));
        if(!lag)assert.ok(front.receive(events.at(-1),p.t));
        const {answer}=front.finish();
        if(fast)assert.equal(answer,fast);
        assert.deepEqual(answer,recheck(ref(p,f),{lag,branch:'fifo'}));
      }
    }
  }
});

test('regional protection matches offline ranking for both mount coordinates',()=>{
  for(const profile of [profiles.four,profiles.headmid]){
    const record=capture(scene,unit,true,profile);
    for(const quality of [false,true]){
      const {ticks,calibration:cfg}=replay(scene,record,'bodyPanel:both60/straight@33+sync',quality);
      const fit=model(quality),params=setting(cfg,quality,true);
      const ref=pipeline(cfg,fit,quality?SIGNAL:DEPTH),events=[];
      const live=predictor(cfg,fit,{regional:true,publish:(v,kind)=>events.push({v,kind})});
      for(const {p,f} of ticks){
        const v=live(p,f);
        assert.deepEqual(v,guarded(ref(p,f),params,!!profile.head));
        if(v.source)assert.equal(events.shift().v,v);
        assert.equal(events.length,0);
      }
    }
  }
});

test('reordered, premature, repeated and expired replies are not allowed to overwrite the lane',()=>{
  const cfg={height:175,speed:120,delay:100,hold:850},front=pointLane(cfg,DEPTH);
  const v={source:[0,160,128],part:'head',left:1,right:0,captured:.1};
  const answer={t:.2,answer:v};
  assert.ok(!front.receive(answer,.15));
  assert.ok(!front.receive(answer,.36));
  assert.ok(!front.receive({...answer,answer:{...v,captured:.21}},.2));
  assert.ok(front.receive(answer,.2));
  v.source[0]=99;
  assert.ok(!front.receive(answer,.21));
  const p={t:.2,x:0,s:24,lean:0,duck:0};
  assert.throws(()=>front.begin({...p,t:.1},null));
  assert.throws(()=>front.begin(p,{t:.13}),/Undelivered/);
  front.begin(p,null);
  assert.equal(front.finish().answer.source[0],0);
  front.begin({...p,t:.4},null);
  const out=front.finish();
  assert.ok(out.degraded);
  assert.equal(out.answer.source,null);
  assert.throws(()=>front.finish());
});
