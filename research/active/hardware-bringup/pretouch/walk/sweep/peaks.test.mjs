import test from 'node:test';
import assert from 'node:assert/strict';
import {fresh} from '../occupancy/fresh.mjs';
import {capture} from './stream.mjs';
import {replay} from './peaks.mjs';
import {surfaces} from './surfaces.mjs';
import {lanes} from './lanes.mjs';

test('secondary may be nearer, farther or solo, preserving intensity/depth correspondence',()=>{
  const scene=fresh[0];
  const r=capture(scene,{kind:'static',wearSeed:3,seed:7,rho:.18,ambient:12,offset:0},true);
  const f=r.frames[0].raw;
  f.depth.fill(0);f.signal.fill(0);f.secondary.fill(0);f.secondarySignal.fill(0);
  f.depth.set([0,117,182,90]);f.signal.set([0,5,6,11]);
  f.secondary.set([122,181,116,0]);f.secondarySignal.set([7,8,9,0]);
  const frames=m=>replay(scene,r,'fixed:'+m,true).ticks.find(t=>t.f).f;
  const near=frames('near'),far=frames('far'),both=frames('both');
  assert.deepEqual(near.views[0].depth.slice(0,4),[122,117,116,90]);
  assert.deepEqual(near.views[0].signal.slice(0,4),[7,5,9,11]);
  assert.deepEqual(far.views[0].depth.slice(0,4),[122,181,182,90]);
  assert.deepEqual(far.views[0].signal.slice(0,4),[7,8,6,11]);
  assert.equal(both.points.length,6);
  assert.deepEqual(both.points,[near.points[1],far.points[2],near.points[3],
    near.points[0],far.points[1],near.points[2]]);
  assert.ok(Object.isFrozen(both.views[0].secondary));
  f.secondary[1]=160;
  const strict=frames('both60');
  assert.deepEqual(strict.views[0].secondary.slice(0,4),[0,0,116,0]);
  assert.deepEqual(strict.views[0].secondarySignal.slice(0,4),[0,0,9,0]);
  assert.deepEqual(frames('near60').views[0].depth.slice(0,4),[0,117,116,90]);
  f.secondary[1]=181;
  const depth=replay(scene,r,'fixed:both').ticks.find(t=>t.f).f;
  assert.deepEqual(depth.points,both.points);
  assert.equal(depth.views[0].secondarySignal,undefined);
});

test('adjacency is physical, not strongest-to-strongest at a depth break or row wrap',()=>{
  const cfg={height:176,speed:130,delay:100,hold:850};
  const p={x:0,s:0,t:.10,duck:0,lean:0};
  const depth=Array(64).fill(0),secondary=depth.slice();
  depth[7]=110;depth[8]=110;depth[9]=170;secondary[9]=110;
  const f={t:0,views:[{x:0,y:135,s:16,fov:45,cols:8,depth,secondary}],
    points:[[-8,164,126],[-3,164,126],[5,164,186],[5,164,126]]};
  const a=surfaces(cfg)(p,f);
  assert.deepEqual(a.map(q=>q.inputs[1]),[1,2,1]);
  assert.deepEqual(a.map(q=>q.inputs[6]),[0,1,0]);
  assert.ok(lanes(cfg)(p,f).source);
});
