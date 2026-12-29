import {test} from 'node:test';
import assert from 'node:assert/strict';
import {crown} from './crown.mjs';

const pose=(t,s=0)=>({s,t,rate:120,duck:0});
const frame=(t,y=168)=>({t,points:[[-13,y,135],[13,y,135]]});
function event(t,kind='between',y=168){
  const all={part:'head',captured:t,source:[0,y,135]};
  return {kind,answers:{all,allPlus:all,measuredPlus:null}};
}

test('a held frame is not independent evidence, a new compatible one is',()=>{
  const check=crown(170);
  const one=event(0),two=event(.1);
  assert.equal(check(pose(.067),frame(0),one).repeat,null);
  assert.equal(check(pose(.083),null,one).repeat,null);
  assert.equal(check(pose(.167),frame(.1),two).repeat,two.answers.all);
  assert.throws(()=>check(pose(.18),frame(.1),two));
});

test('a prior high surface can delay a marginal bridge only, never a direct measurement or imminent cue',()=>{
  const check=crown(170),clear=event(0,'point',175),high=event(.1);
  assert.equal(check(pose(.067),frame(0,175),clear).prior,clear.answers.all);
  assert.equal(check(pose(.167),frame(.1),high).prior,null);
  assert.equal(check(pose(.183,70),null,high).prior,high.answers.all);
  const deep=event(.2,'between',162);
  assert.equal(check(pose(.267),frame(.2,162),deep).repeat,deep.answers.all);
});
