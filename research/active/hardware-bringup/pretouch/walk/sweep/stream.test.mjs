import test from 'node:test';
import assert from 'node:assert/strict';
import {fresh} from '../occupancy/fresh.mjs';
import {observe} from '../occupancy/harness.mjs';
import {capture,replay} from './stream.mjs';
import {encode,decode} from './pool.mjs';

const unit={seed:911,ambient:4,rho:.18,kind:'static',offset:0,wearSeed:95};
test('static reproduces old raw grid, delivery and contacts of all sample families',()=>{
  for(let id=0;id<96;id+=4){
    const sc=fresh[id],old=observe(sc,{...unit,error:0,id});
    const r=capture(sc,unit),now=replay(sc,decode(encode(r)),'fixed');
    assert.deepEqual(old.hit,now.hit);
    assert.equal(old.stop,now.stop);
    assert.equal(now.ticks.length,old.ticks.length);
    for(const [i,{p,f}] of now.ticks.entries()){
      assert.deepEqual(old.ticks[i].p,p);
      assert.equal(f?.t,old.ticks[i].f?.t);
      if(!f)continue;
      assert.ok(f.t<=p.t-.1+1e-8);
      assert.deepEqual(f.views[0].depth,old.ticks[i].f.views[0].depth);
      assert.equal(f.points.length,old.ticks[i].f.points.length);
      for(const [j,q] of f.points.entries())for(let k=0;k<3;k++)
        assert.ok(Math.abs(q[k]-old.ticks[i].f.points[j][k])<.00005);
    }
  }
});

test('orientation branches share one recording without disclosing truth or optional return data',()=>{
  const scene=fresh[33],r=capture(scene,{...unit,kind:'walk',offset:-2});
  const values=mode=>replay(scene,r,mode).ticks.filter(t=>t.f).map(t=>t.f);
  const fixed=values('fixed');
  for(const mode of ['fixed','start','imu','attitude','oracle']){
    const f=values(mode);
    for(const [i,q] of f.entries()){
      assert.deepEqual(q.views[0].depth,fixed[i].views[0].depth);
      assert.equal(q.views[0].signal,undefined);
      assert.equal(q.views[0].zones,undefined);
    }
    if(mode!=='fixed')assert.notDeepEqual(f.map(q=>q.points),fixed.map(q=>q.points));
  }
  const signal=replay(scene,r,'imu',true).ticks.find(x=>x.f).f.views[0].signal;
  assert.deepEqual(signal,Array.from(r.frames[0].raw.signal));
  assert.ok(Object.isFrozen(signal));
});
