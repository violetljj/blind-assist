import {test} from 'node:test';
import assert from 'node:assert/strict';
import {counterfactual,identical} from './invisible.mjs';
import {capture,course} from './stream.mjs';
import {profiles} from './acquisition.mjs';

const unit={kind:'walk',rho:.32,wearSeed:911,seed:1753,ambient:15,offset:-1.2};
function trial(x,y,motion='straight'){
  const scene=[{id:'target',name:'test',x,y,s:275,w:12,h:10,d:8}];
  return {id:0,positive:true,spec:{cfg:{height:176,speed:123},scene,motion}};
}

test('chest stream cannot tell an offset-head touch from a clear route',()=>{
  const scene=trial(20,163,[{s:20,lean:7}]);
  const record=capture(scene,unit,true,profiles.field);
  const alt=counterfactual(scene);
  assert.equal(alt.offset,0);
  assert.equal(course(alt.scene).hit,null);
  assert.ok(alt.end>course(scene).stop);
  assert.equal(identical({scene,record},alt),course(scene).poses.length);
  assert.equal(counterfactual(trial(0,163)),null);
});

test('a forehead can stay centred when a shoulder moves aside',()=>{
  const scene=trial(30,137);
  const record=capture(scene,unit,true,profiles.head);
  const alt=counterfactual(scene,true);
  assert.equal(alt.offset,6);
  assert.equal(course(alt.scene).hit,null);
  assert.equal(identical({scene,record},alt),course(scene).poses.length);
  assert.throws(()=>identical({scene,record:{...record,profile:profiles.field}},alt),/moved/);
});
