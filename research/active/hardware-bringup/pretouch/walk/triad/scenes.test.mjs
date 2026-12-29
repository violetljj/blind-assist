import test from 'node:test';
import assert from 'node:assert/strict';
import {prepare,LEAD} from '../engine.mjs';
import {logPath} from '../run.mjs';
import {scenes} from './scenes.mjs';

test('two disjoint sets of geometry; within each pair only x OR y of target changes',()=>{
  assert.equal(scenes.length,64);
  assert.ok(scenes.every((s,i)=>s.id===i));
  const families=new Set(scenes.map(s=>s.family));
  assert.equal(families.size,8);
  for(const family of families){
    const heights=new Set(),fronts=new Set();
    for(const split of ['tune','check'])for(const variant of [0,1]){
      const pair=scenes.filter(s=>s.family===family&&s.split===split&&s.variant===variant);
      assert.deepEqual(pair.map(s=>s.positive),[true,false]);
      const [a,b]=pair.map(s=>s.spec);
      const [target,...back]=a.scene,[other,...rest]=b.scene;
      assert.equal(target.id,'target');
      assert.deepEqual(back,rest);
      assert.deepEqual(a.motion,b.motion);
      assert.deepEqual(a.cfg,b.cfg);
      const keys=Object.keys(target).filter(k=>target[k]!==other[k]);
      assert.equal(keys.length,1);
      assert.ok(['x','y'].includes(keys[0]));
      assert.ok(a.cfg.speed>=90&&a.cfg.speed<=140);
      heights.add(a.cfg.height);
      fronts.add(target.s-target.d/2);
    }
    assert.equal(heights.size,4);
    assert.equal(fronts.size,4);
  }
});

test('edit.target changes only the target, leaving the far reflector fixed',()=>{
  let reflectors=0;
  for(const {spec} of scenes){
    const {objects:[target,...back]}=prepare({...spec,edit:{target:{rho:.04}}},false);
    assert.equal(target.rho,.04);
    for(const b of back){
      assert.equal(b.rho,.85);
      assert.ok(b.y-b.h/2>spec.cfg.height);
      assert.ok(b.s-b.d/2>400);
      reflectors++;
    }
  }
  assert.equal(reflectors,8);
});

test('continuous geometry judge: intended first contacts, clear passes and phase coverage',()=>{
  const parts={head:0,left:0,right:0},phases={tune:new Set(),check:new Set()};
  for(const {id,spec,split,positive} of scenes){
    const {cfg,objects,poses}=prepare(spec);
    const log=logPath(cfg,objects);
    let prev=poses[0],settled=0;
    for(const p of poses){
      if(p.s>400)break;
      log.add(p);
      if(p.x!==prev.x||p.lean!==prev.lean||p.duck!==prev.duck)settled=p.t;
      prev=p;
    }
    assert.ok(prev.s>=400-cfg.speed/60-1e-7);
    const hit=log.events[0];
    assert.equal(!!hit,positive,'scene '+id);
    if(!hit)continue;
    assert.equal(hit.id,'target');
    assert.ok(hit.t-settled>=LEAD,'late change of pose in '+id);
    parts[hit.part]++;
    // 60 Hz poses, four ticks per nominal 15 Hz acquisition.
    phases[split].add(Math.floor(hit.t*60)%4);
  }
  assert.deepEqual(parts,{head:24,left:4,right:4});
  for(const set of Object.values(phases))assert.equal(set.size,4);
});
