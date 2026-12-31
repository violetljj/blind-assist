import assert from 'node:assert/strict';
import test from 'node:test';
import {neckRig,hardware} from '../filament/neck-rig.mjs';
import {neckReader} from '../filament/neck.mjs';
import {routes} from '../filament/neck-bench.mjs';
import {gait} from '../filament/gait.mjs';
import {inertial,inertialReader} from './inertial.mjs';

const unit={kind:'rough',wearSeed:7161,offset:4};
function path({lean=0,pitch=0,roll=0,yaw=0,initial=0}={}){
  return Array.from({length:121},(_,i)=>{
    const u=Math.min(1,Math.max(0,(i-18)/10));
    return {t:i/60,x:0,duck:0,lean:initial+lean*u,pitch:pitch*u,roll:roll*u,yaw:yaw*u};
  });
}

test('static initial offset remains unobservable in both noisy streams',()=>{
  const left=path({initial:-6,yaw:15,pitch:-7}),right=path({initial:6,yaw:15,pitch:-7});
  const a=neckRig(left,27,{name:'stress',unit}),b=neckRig(right,27,{name:'stress',unit});
  for(let k=-100;k<=200;k++)for(const device of ['head','chest'])assert.deepEqual(a[device](k),b[device](k));
  assert.deepEqual(inertial(left,27,{unit,condition:'hard'}),inertial(right,27,{unit,condition:'hard'}));
});

test('ideal rotation in place and translation with opposing tilt give different estimates',()=>{
  const opts={unit:{kind:'static'},condition:'ideal'};
  for(const q of [{yaw:25},{roll:15},{pitch:-12,roll:-14,yaw:18}]){
    const {cm}=inertial(path(q),4,opts);
    assert.ok(cm.every(x=>Math.abs(x)<1e-5));
  }
  for(const sign of [-1,1]){
    const {cm}=inertial(path({lean:sign*7,roll:sign*12,yaw:25}),4,opts);
    assert.ok(cm.every(x=>x*sign>=-1e-5));
    assert.ok(cm.at(-1)*sign>5);
  }
});

test('causal prefix, skipped requests and release timing match the original paired receiver',()=>{
  const p=routes(4,7917),poses=gait(p.poses,p.key,'counter');
  for(const [condition,name] of [['room','normal'],['hard','stress']]){
    const {delay,hz}=hardware[name],rig=neckRig(poses,p.key,{unit,name});
    let now=0;
    const guarded=Object.fromEntries(['head','chest'].map(d=>[d,k=>{
      const release=Math.floor((now-delay)*hz+1e-8)/hz;
      assert.ok(k<0||k/100+.008<=release+1e-9);
      return rig[d](k);
    }]));
    const skip=inertialReader(guarded,condition);
    const base=neckReader(neckRig(poses,p.key,{unit,name}),name);
    const expected=inertial(poses,p.key,{unit,condition});
    for(const i of [0,3,5,12,27,40,61,106,172,240]){
      now=i/60;
      const x=skip(now),ref=base(now);
      assert.equal(x.index,ref.index);
      assert.equal(x.fused,ref.fused);
      assert.equal(x.ok,ref.index>=0);
      assert.equal(x.cm,expected.cm[i]);
      assert.deepEqual(skip(now),x);
    }
    for(const n of [28,88,157]){
      const prefix=inertial(poses.slice(0,n),p.key,{unit,condition});
      assert.deepEqual(prefix.cm,expected.cm.slice(0,n));
      assert.deepEqual(prefix.ok,expected.ok.slice(0,n));
    }
    assert.throws(()=>skip(.2),/clock/);
  }
});

test('reject unknown conditions and malformed samples',()=>{
  assert.throws(()=>inertial(path(),5,{unit,condition:'unknown'}),/condition/);
  const rest=()=>[0,1,0,0,0,0];
  assert.throws(()=>inertialReader({head:()=>[NaN],chest:rest}),/sample/);
  const read=inertialReader({head:k=>k===3?[0,1,0,NaN,0,0]:rest(),chest:rest});
  assert.throws(()=>read(.5),/sample/);
});
