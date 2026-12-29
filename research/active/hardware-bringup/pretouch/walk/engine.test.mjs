import {test} from 'node:test';
import assert from 'node:assert/strict';
import {simulate,prepare} from './engine.mjs';
import {expand} from './pool.mjs';
import {validateRun} from './run.mjs';
import {demoTarget} from './course.mjs';
import {compare} from './bench.mjs';
const fast={physics:false,res:8,noise:false};
test('early stop matches full trajectory, sensor counters and score before impact',()=>{
  const spec={cfg:{ambient:42},edit:{o1:{h:3,rho:.17}}};
  const a=simulate(spec),b=simulate({...spec,until:'contact'});
  const {steps:all,...r}=a.result,{steps:cut,...s}=b.result;
  assert.ok(cut<all/3);
  assert.deepEqual(r,s);
  assert.deepEqual(a.result,simulate(validateRun(a.run)).result);
  const base=compare(a.run.cfg,a.run.objects,a.run.poses).rows[0];
  for(const k of ['first','frames','valid','requests','seconds'])assert.equal(r[k],base[k]);
});
test('one sensor pass for multiple policies; no causal metadata in delivered frame',()=>{
  const spec={scene:1,motion:'return',until:'contact'};
  let calls=0,seen=0;
  const {result:r,policies}=simulate(spec,{policies:{
    clone(p,f,v){calls++;if(f){
      assert.ok(f.t+.1<=p.t+1e-8);assert.deepEqual(Object.keys(f).sort(),['points','t','views']);
      seen++;
    }return v},
    noSource(){return {left:1,right:1}},
    quiet(){return {left:0,right:0}}
  }});
  assert.equal(calls,r.steps);assert.equal(seen,r.frames);
  assert.equal(r.hit.id,'o2');assert.ok(r.related>r.first+2);
  assert.deepEqual(policies.clone,policies.baseline);
  assert.equal(policies.noSource.outcome,'unmatched');assert.equal(policies.quiet.outcome,'silent');
});
test('control is applied on the following tick; motion and scene seed are independent of noise',()=>{
  const demo=simulate({motion:'demo',cfg:fast});
  const controlled=simulate({cfg:fast},{control:p=>demoTarget(p.s)});
  assert.equal(demo.result.hit,null);assert.deepEqual(controlled.run,demo.run);
  const random={scene:'random',sceneSeed:123,motion:[{s:20,x:40,lean:-8},{s:120,duck:18}]};
  const a=prepare(random),b=prepare({...random,cfg:{seed:121}});
  assert.deepEqual(a.objects,b.objects);
  assert.deepEqual(a.poses,b.poses);
  assert.equal(a.poses[30].lean,-8);
  assert.deepEqual(a,validateRun(a));
  for(const bad of [{bogus:1},{scene:1,edit:{o7:{x:2}}},{cfg:{speeed:2}},{cfg:{res:48}},
    {rho:1},{motion:[{s:20},{s:19}]},{motion:'typo'}])
    assert.throws(()=>simulate(bad));
});
test('stable grid index, no mutations of base, invalid keys fail before a sweep',()=>{
  const base={scene:1,edit:{o1:{x:110}}},grid={'cfg.seed':[1,3],'edit.o1.rho':[.3,.7]};
  const x=expand({base,grid});
  assert.equal(x.count,4);assert.equal(x.item(2).spec.cfg.seed,1);
  assert.deepEqual(x.item(3).spec.edit.o1,{x:110,rho:.3});
  assert.equal(base.edit.o1.rho,undefined);assert.throws(()=>x.item(0));
  assert.throws(()=>expand({grid:{'cfg.notReal':[123]}}));
});
