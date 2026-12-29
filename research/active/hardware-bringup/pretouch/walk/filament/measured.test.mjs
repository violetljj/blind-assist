import {test} from 'node:test';
import assert from 'node:assert/strict';
import {reviewSupport,guards} from './measured.mjs';

const pose={t:.2,x:0,duck:0,lean:0};
const frame=new Map([[.1,[[-9,163,126],[9,163,126],[-9,155,126],[9,155,126]]]]);
const at=(x,y,part='head')=>({source:[x,y,126],captured:.1,part,left:.57,right:0});
test('every guard preserves direct and silent estimates',()=>{
  assert.deepEqual(reviewSupport(frame,at(-9,163),pose,170),{kind:'point',accepted:guards});
  assert.deepEqual(reviewSupport(frame,{left:0,right:0},pose,170),{kind:'quiet',accepted:guards});
  assert.throws(()=>reviewSupport(frame,{...at(0,163),captured:.2},pose,170));
});
test('interpolated head edges, shoulders and current lateral motion stay separate',()=>{
  assert.deepEqual(reviewSupport(frame,at(0,163),pose,170).accepted,['all','inside','deep']);
  assert.deepEqual(reviewSupport(frame,at(0,155),pose,170).accepted,['all','inside','deep','crown']);
  assert.deepEqual(reviewSupport(frame,at(0,155,'left'),pose,170).accepted,['all','head','inside','deep','crown']);
  assert.equal(reviewSupport(frame,at(0,155),{...pose,lean:-9},170).accepted.includes('deep'),false);
  const high=new Map([[.1,[[-12,169,126],[12,169,126]]]]);
  assert.deepEqual(reviewSupport(high,at(0,169),pose,170).accepted,['all']);
});
