import {test} from 'node:test';
import assert from 'node:assert/strict';
import {makeHint,expand,offsetPose} from './hints.mjs';

test('the external side channel is neither a future sample nor an IMU estimate',()=>{
  const poses=Array.from({length:24},(_,i)=>({t:i/60,lean:i<6?0:i<=11?4:-5}));
  const ticks=poses.map(({t})=>({p:{t,x:0,lean:0},f:null}));
  const obs={ticks,origins:new Map(),calibration:{mount:'chest'},unit:{wearSeed:17}};
  const side=makeHint(obs,poses,'side'),oracle=makeHint(obs,poses,'exact');
  assert.deepEqual(side.ticks.map(t=>t.p.lean),Array(12).fill(0)
    .concat(Array(6).fill(6),Array(6).fill(-6)));
  assert.deepEqual(oracle.ticks.map(t=>t.p.lean),poses.map(t=>t.lean));
  assert.equal(side.ticks[12].p.x,0);
  const head=makeHint({...obs,calibration:{mount:'forehead'}},poses,'side');
  assert.equal(head.ticks[12].p.x,-6);
  assert.ok(ticks.every(t=>t.p.lean===0));
  assert.throws(()=>makeHint(obs,poses,'near'),/Unsupported/);
});

test('virtual heads share no state, never suppress the centre or move the forehead anchor',()=>{
  const calls=[];
  const run=expand(()=>{
    const trace=[];calls.push(trace);
    return p=>{
      trace.push(p.lean);
      return {left:p.lean===0?(p.t<1?.5:0):p.lean<0?.9:1,right:0};
    };
  },6)({mount:'chest'});
  assert.equal(run({x:0,lean:0,t:0}).left,.5);
  assert.equal(run({x:0,lean:0,t:1}).left,1);
  assert.deepEqual(calls,[[0,0],[-6,-6],[6,6]]);
  const shifted=offsetPose({},-6,true);
  assert.equal(shifted.x+shifted.lean,0);
});
