import {test} from 'node:test';
import assert from 'node:assert/strict';
import {bridge,variants} from './bridge.mjs';

test('a retained sample stays marked missing, expires at 0.5 s from exposure',()=>{
  const step=bridge('hold'),gap={ok:false,cm:0,age:null};
  assert.deepEqual(step(0,gap),{cm:0,observed:false,retained:false});
  step(.1,{ok:true,age:.1,cm:6});
  assert.deepEqual(step(.32,gap),{cm:6,observed:false,retained:true});
  assert.deepEqual(step(.50,gap),{cm:0,observed:false,retained:false});
  assert.throws(()=>step(.51,{ok:true,age:.4,cm:6}));
  assert.throws(()=>bridge()(.01,{ok:true,cm:-2,age:.2}));
});
test('gradual decay uses no future heads and immediately accepts a reversal',()=>{
  const rows=Array.from({length:31},(_,k)=>({ok:k===6||k===28,cm:k===28?-5:6,age:.10}));
  const a=variants(rows);
  assert.deepEqual(variants(rows.slice(0,23)).fade,a.fade.slice(0,23));
  assert.equal(a.hold[20],6);
  assert.ok(a.fade[20]>0&&a.fade[20]<6);
  assert.equal(a.instant[20],0);
  assert.equal(a.fade[28],-5);
});
