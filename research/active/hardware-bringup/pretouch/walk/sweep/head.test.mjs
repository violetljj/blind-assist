import test from 'node:test';
import assert from 'node:assert/strict';
import {capture,course} from './stream.mjs';
import {profiles,mountInputs} from './acquisition.mjs';
import {replay} from './evaluate.mjs';
import {worldPolicies} from './blind-body.mjs';
import {motion} from './imu.mjs';

const unit={kind:'static',offset:0,wearSeed:4,seed:5,ambient:4,rho:.18};
const shape={id:'target',name:'beam',x:0,y:165,s:250,w:144,h:9,d:8};
const scene=lean=>({spec:{cfg:{height:175,speed:120},scene:[shape],
  motion:[{s:0,x:7,lean,duck:3}]}});

test('a forehead rig follows the head, not a phantom torso shift',()=>{
  const sc=scene(-6),profile=profiles.headmid;
  const a=capture(sc,unit,true,profile),b=capture(sc,unit,true,profiles.four);
  const {poses}=course(sc);
  let moved=false;
  for(const [i,{actual:f}] of a.frames.entries()){
    const p=poses[4*i],chest=b.frames[i].actual;
    assert.equal(f.pitch,-8);
    assert.equal(f.x-chest.x,p.lean);
    assert.equal(f.y-chest.y,31);
    moved||=p.lean!==0;
  }
  assert.ok(moved);
  const obs=replay(sc,a,'fixed/straight@33+sync');
  for(const {p,f} of obs.ticks){
    assert.equal(p.x,0);assert.equal(p.lean,0);assert.equal(p.duck,0);
    if(f){
      const v=f.views[0];
      assert.equal(v.x,0);assert.equal(v.y,165);
      const real=poses.find(s=>s.t===f.t);
      const test={source:[0,165,230],captured:f.t};
      const v0=worldPolicies(obs,{point:()=>()=>test}).point()();
      assert.deepEqual(v0.source,[real.x+real.lean,165-real.duck,230]);
    }
  }
});

test('no knowledge of hidden head shift leaks through rebasing identical measurements',()=>{
  const a=scene(-6),b=scene(7),rec=capture(a,unit,true,profiles.headmid);
  const pub=sc=>replay(sc,rec,'fixed/straight@33+sync').ticks;
  assert.deepEqual(pub(a),pub(b));
});

test('deliberate eye-line turn reaches the rate sensor, including for a stationary mount',()=>{
  for(const kind of ['static','walk']){
    const profile={...profiles.headlow,glance:22};
    const sample=motion(...mountInputs({...unit,kind},profile));
    for(let i=0;i<=38;i++){
      const t=i/15,a=sample.at(t),m=sample.read(t);
      assert.ok(Math.abs(m.yaw-(a.yaw-sample.at(0).yaw))<.4);
    }
    const neutral=motion(...mountInputs({...unit,kind},profiles.headlow));
    assert.ok(Math.abs(sample.at(1.2).yaw-neutral.at(1.2).yaw+22)<1e-8);
  }
});
