import {test} from 'node:test';
import assert from 'node:assert/strict';
import {surfaces,schema,fields} from './surfaces.mjs';

function trial(returnAtEdge){
  const cfg={height:176,speed:120};
  const p={t:.1,s:10,x:0,lean:0,duck:0};
  const depth=Array(64).fill(0),signal=depth.slice();
  depth[9]=depth[10]=120;
  signal[9]=returnAtEdge;signal[10]=100;
  const f={t:0,views:[{x:0,y:135,s:16,depth,fov:45,signal}],
    points:[[10,162.5,136],[22,162.5,136]]};
  const get=(quality,edge)=>surfaces(cfg,quality,edge)(p,f)[0].inputs;
  const old=get(false,false),base=get(false,true),extended=get(true,true);
  assert.deepEqual(base.slice(0,fields.length),old);
  const spec=schema(true),names=spec.fields.concat(spec.extras);
  assert.deepEqual(extended.slice(0,spec.fields.length),base);
  assert.equal(names.length,extended.length);
  assert.equal(new Set(names).size,names.length);
  return Object.fromEntries(names.map((name,i)=>[name,extended[i]]));
}

test('fractional silhouette: same distances, brightness only changes the quality branch',()=>{
  const full=trial(100),sliver=trial(8);
  for(const name of schema(true).fields)assert.equal(full[name],sliver[name]);
  assert.equal(full.edgeClear,0);
  assert.ok(full.fillClear< -4);
  assert.ok(sliver.fillClear>4);
  assert.ok(full.optimistic<full.fillClear&&sliver.fillClear<sliver.pessimistic);
});
