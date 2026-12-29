import test from 'node:test';
import assert from 'node:assert/strict';
import {course,replay} from './stream.mjs';
import {replay as peaks} from './peaks.mjs';
import {project} from './optical.mjs';
import {bodyEstimate,worldPolicies} from './blind-body.mjs';

// Same synthetic ranges, deliberately different base motion. No optical capture.
const moving=[{s:0,x:23,duck:19,lean:7}];
function fixture(motion=moving,dual=true,contact=false){
  const scene={spec:{motion,cfg:{height:175,speed:120},scene:contact?
    [{id:'target',name:'挡板',x:0,y:149,s:200,w:136,h:44,d:16}]:[]}};
  const {poses}=course(scene);
  const frames=[0,4,8,12].map(i=>{
    const p=poses[i],t=p.t;
    const channel=(j,value)=>Array.from({length:64},(_,k)=>k===j?value:0);
    const raw={t,depth:channel(8,125),signal:channel(8,31),
      secondary:channel(12,99),secondarySignal:channel(12,23)};
    const actual={t,x:p.x+.75,y:175-p.duck-41-.5,s:p.s+16+.25,pitch:9,yaw:-2,roll:3};
    return {raw,actual};
  });
  const record={unit:{},frames};
  return dual?peaks(scene,record,'oracle:both',true):replay(scene,record,'fixed',true);
}

test('three body estimates change only the replay inputs, never the judge or source',()=>{
  const obs=fixture(moving,true,true),before=structuredClone(obs);
  assert.ok(obs.hit);
  for(const variant of ['noLean','rigid','straight']){
    const copy=bodyEstimate(obs,variant);
    assert.notEqual(copy.ticks,obs.ticks);
    assert.notEqual(copy.calibration,obs.calibration);
    assert.deepEqual(copy.calibration,obs.calibration);
    assert.equal(copy.hit,obs.hit);
    assert.equal(copy.stop,obs.stop);
    assert.equal(copy.boxes,obs.boxes);
    copy.unit.mode=variant;
    for(const [i,{p,f}] of copy.ticks.entries()){
      const orig=obs.ticks[i];
      assert.deepEqual(p,{...orig.p,lean:0,duck:variant==='noLean'?orig.p.duck:0,
        x:variant==='straight'?0:orig.p.x});
      assert.equal(f?.t,orig.f?.t);
      if(variant==='noLean')assert.deepEqual(f,orig.f);
      assert.ok(Object.isFrozen(p));
    }
  }
  assert.deepEqual(obs,before);
  assert.throws(()=>bodyEstimate(obs,'unknown'),RangeError);
});

test('reprojection uses sample not delivery pose, keeps residual offsets and both returns',()=>{
  const obs=fixture();
  const sample=obs.ticks[4].p;
  const i=obs.ticks.findIndex(({f})=>f?.t===sample.t);
  const {p,f}=obs.ticks[i];
  assert.notEqual(p.x,sample.x);
  assert.notEqual(p.duck,sample.duck);
  for(const variant of ['straight','rigid']){
    const result=bodyEstimate(obs,variant).ticks[i].f,v=result.views[0];
    const expected={...f.views[0],x:(variant==='straight'?0:sample.x)+.75,y:133.5};
    assert.deepEqual(v,expected);
    const points=[v.depth,v.secondary].flatMap(depth=>project({t:f.t,depth},expected).points);
    assert.equal(points.length,2);
    assert.deepEqual(result.points,points);
    assert.ok(Object.isFrozen(result)&&Object.isFrozen(v)&&Object.isFrozen(result.points[1]));
  }
});

test('given identical measurements, hidden base motion cannot change public ticks',()=>{
  for(const dual of [false,true]){
    const a=bodyEstimate(fixture(moving,dual),'straight');
    const b=bodyEstimate(fixture('straight',dual),'straight');
    assert.deepEqual(a.ticks,b.ticks);
    const c=bodyEstimate(fixture([{s:0,x:23}],dual),'rigid');
    assert.deepEqual(bodyEstimate(fixture(moving,dual),'rigid').ticks,c.ticks);
    const d=bodyEstimate(fixture([{s:0,x:23,duck:19}],dual),'noLean');
    assert.deepEqual(bodyEstimate(fixture(moving,dual),'noLean').ticks,d.ticks);
  }
});

test('a future or off-grid timestamp cannot silently read a future pose',()=>{
  const obs=fixture(),tick=obs.ticks.find(({f})=>f);
  for(const t of [tick.p.t+.1,.003]){
    tick.f={...tick.f,t};
    assert.throws(()=>bodyEstimate(obs,'straight'),/missing acquisition/);
  }
});

test('only the offline judge re-registers the source, at capture not at delivery',()=>{
  const out={left:.7,right:0,captured:.2,source:[-3,160,250]};
  const obs={origins:new Map([[.2,[14,-8]],[.3,[19,-11]]])};
  const make=worldPolicies(obs,{probe:()=>()=>out});
  assert.deepEqual(make.probe({})({t:.3},null),{...out,source:[11,152,250]});
  assert.deepEqual(out.source,[-3,160,250]);
});
