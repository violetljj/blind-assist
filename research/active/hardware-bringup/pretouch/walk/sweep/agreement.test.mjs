import {test} from 'node:test';
import assert from 'node:assert/strict';
import {agreement,deltaCounts} from './precision.mjs';
import {steps} from './rebuild.mjs';

test('record a peak rounding difference without accepting a discrete decision change',()=>{
  const active={name:'x',peak:.9,earlyPeak:.45,first:.5,outcome:'timely'};
  const check=(change)=>agreement([{...active,...change}],[active],deltaCounts());
  const counts=deltaCounts();
  assert.ok(agreement([{...active,peak:.9+Number.EPSILON}],[active],counts));
  assert.equal(counts.peak,1);assert.equal(counts.rows,1);
  assert.ok(!check({earlyPeak:.45-Number.EPSILON}));
  assert.ok(!check({first:.5+Number.EPSILON}));
  assert.ok(!check({outcome:'late'}));
  assert.ok(!check({peak:NaN}));
  assert.ok(!check({peak:.91}));
  assert.ok(!agreement([],[active],counts));
});

test('the reproducible run plan fits the original models before any score or comparison',()=>{
  const main=steps('main',1),full=steps('study',1);
  assert.deepEqual(main.filter(t=>t.file==='record').map(t=>t.args[0]),['fit','field']);
  assert.deepEqual(full.slice(0,4).map(t=>t.file),['record','extract','learn','learn']);
  assert.equal(full.at(-1).file,'verify');
  for(const key of ['exam','field','head','stress','shoulder']){
    assert.equal(full.filter(t=>t.file==='record'&&t.args[0]===key).length,1);
  }
  assert.throws(()=>steps('wrong',1));
  assert.throws(()=>steps('study',0));
});
