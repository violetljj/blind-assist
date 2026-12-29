import test from 'node:test';
import assert from 'node:assert/strict';
import {fresh} from '../occupancy/fresh.mjs';
import {motion} from './imu.mjs';
import {panelFrames,planeBias} from './panel.mjs';
import {assisted} from './assist.mjs';
import {capture,replay} from './stream.mjs';

test('normal estimated from depth corrects startup bias but accepts a wrong reference',()=>{
  for(let i=1;i<=24;i++){
    const track=motion('rough',i,(i%2?2:-2)),init=track.read(0),start=track.at(0);
    for(const err of [0,2,-2]){
      const b=planeBias(panelFrames(start,i*556,err),init);
      assert.ok(b&&b.rms<1);
      assert.ok(Math.abs(init.yaw+b.yaw+err-start.yaw)<.25);
      assert.ok(Math.abs(init.pitch+b.pitch-start.pitch)<.25);
    }
  }
  assert.equal(planeBias([],{pitch:0,yaw:0,roll:0}),null);
});

test('assist does not change depth or delivery, uses no future optical truth',()=>{
  const scene=fresh[1];
  const r=capture(scene,{kind:'walk',seed:5,wearSeed:7,offset:2,rho:.18,ambient:65,id:scene.id});
  const orig=replay(scene,r,'imu').ticks;
  for(const mode of ['panel','tilt','yaw','fused','drift','skew']){
    const trial=assisted(scene,r,mode);
    assert.equal(trial.unit.mode,mode);
    const clone=structuredClone(r);
    for(const f of clone.frames.slice(1))f.actual={};
    const again=assisted(scene,clone,mode);
    assert.deepEqual(trial.ticks,again.ticks);
    for(const [i,{p,f}] of trial.ticks.entries()){
      assert.equal(p.t,orig[i].p.t);
      assert.equal(f?.t,orig[i].f?.t);
      if(!f)continue;
      assert.deepEqual(f.views[0].depth,orig[i].f.views[0].depth);
      assert.equal(f.views[0].signal,undefined);
    }
  }
});
