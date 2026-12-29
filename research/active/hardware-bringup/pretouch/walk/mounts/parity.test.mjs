import {test} from 'node:test';
import assert from 'node:assert/strict';
import {trial,scenes,station} from './cases.mjs';
import {simulate,defaults} from '../engine.mjs';
import {evaluate} from './batch.mjs';

test('every family has a hit and a geometrically clear path',()=>{
  for(const c of scenes)assert.equal(!!trial(c.id).hit,c.positive);
  for(const [mount,xyz] of [
    ['chest',[[0,135,16]]],['pair',[[-3,135,16],[3,135,16]]],['dual',[[-17,137,13],[17,137,13]]]
  ])assert.deepEqual(station({...defaults,mount},trial(0).run.poses[0]).map(c=>[c.x,c.y,c.s]),xyz);
});

test('delivered-only sweep agrees with full walking API across all scenes, both stock layouts',()=>{
  for(const c of scenes)for(const mount of ['chest','dual']){
    const {run}=trial(c.id);
    Object.assign(run.cfg,{mount,pitch:7,ambient:19,seed:571});
    run.objects[0].rho=.31;
    const a=evaluate(c.id,mount,7,.31,19,571),b=simulate(run,{until:'contact'}).result;
    for(const k of ['stop','outcome','requests','first','related','lead','seconds','frames','valid'])
      assert.equal(a[k],b[k],c.name+' '+mount+' '+k);
  }
});
