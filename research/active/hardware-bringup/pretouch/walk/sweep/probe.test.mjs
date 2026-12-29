import {test} from 'node:test';
import assert from 'node:assert/strict';
import {createProbe} from './probe.mjs';
import {primary} from './choices.mjs';

test('standalone probe is reproducible, shares a clock and hides motion labels',()=>{
  const probe=createProbe();
  const input={spec:{scene:0,motion:[{s:20,lean:6,duck:3,x:-2}]},frames:true,trace:'R'};
  const a=probe(input),b=probe(input);
  assert.deepEqual(a,b);
  assert.equal(a.mode,primary);
  assert.deepEqual(Object.keys(a.methods),['p1','R']);
  assert.equal(a.inputs.ticks.length,a.trace.ticks.length);
  assert.equal(a.inputs.ticks.filter(t=>t.f).length,a.delivered);
  for(const {p,f} of a.inputs.ticks){
    assert.equal(p.x,0);assert.equal(p.lean,0);assert.equal(p.duck,0);
    if(!f)continue;
    assert.equal(f.views.length,1);
    assert.equal(f.views[0].depth.length,64);
    assert.ok(!('signal' in f.views[0]));
    assert.ok(!('actual' in f)&&!('scene' in f));
    assert.ok(p.t>=f.t+.033-1e-8);
  }
  assert.deepEqual(probe({spec:input.spec}).methods,a.methods);
});

test('probe accepts an empty route, rejects missing artifacts and invalid requests',()=>{
  const probe=createProbe();
  const blank=probe({spec:{scene:[],cfg:{noise:false}},mount:'forehead',frames:'signal'});
  assert.equal(blank.hit,null);
  assert.equal(blank.valid,0);
  assert.equal(blank.inputs.calibration.mount,'forehead');
  assert.ok(blank.inputs.ticks.some(t=>t.f?.views[0].signal?.length===64));
  assert.throws(()=>probe({spec:{},kind:'teleport'}),/Unknown/);
  assert.throws(()=>probe({spec:{},mount:'dual'}),/Unknown/);
  assert.throws(()=>probe({stage:'field',pair:0}),/artifact/);
  assert.throws(()=>probe({spec:{},mount:'chest',seed:1234}),/Unknown/);
  assert.throws(()=>probe({spec:{cfg:{delay:50}}}),/latency/);
  assert.equal(probe({spec:{scene:[]}}).methods.p1.outcome,'quiet');
});
