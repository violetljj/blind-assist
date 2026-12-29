import assert from 'node:assert/strict';
import {test} from 'node:test';
import {comparison,resample} from './paired.mjs';

test('experimental unit is a geometry pair, not a seed or a frame',()=>{
  const a=[1,0,1,0,1,0],b=[0,1,0,1,0,0];
  const c=comparison();
  for(const id of [0,2])for(const kind of ['walk','rough'])
    c.add({id,kind,family:'roof'},id===0?b:a,a);
  const t=c.summary();
  assert.equal(t.n,4);assert.equal(t.family.roof.n,4);
  assert.equal(t.kind.walk.timely.up,1);
  assert.equal(t.fp.net,-2);
  const z=resample(t.geometries,400);
  assert.equal(z.size,2);assert.equal(z.count,2);
  assert.deepEqual(z.metrics.timely.pp,[0,100]);
  assert.deepEqual(z.metrics.fp.pp,[-100,0]);
  assert.deepEqual(z.metrics.both.signs,[0,1,1]);
  assert.throws(()=>resample([{...t.geometries[0],n:3},t.geometries[1]]));
});
