import {test} from 'node:test';
import assert from 'node:assert/strict';
import {createOptical,project} from './optical.mjs';

const c={t:.25,x:0,y:0,s:0,pitch:0,roll:0,yaw:0};
const panel=(d,rho=.5)=>({x:0,y:0,s:d+1,w:600,h:600,d:2,rho});
// Left half of zone 27 sees the near panel, the rest sees the backstop.
const mixed=(d,rho=.5)=>[{...panel(100,rho),x:-70,w:130},panel(d,.86)];
const sense=(objects,cfg={})=>createOptical({dual:true,seed:413,...cfg},objects);
const near=(d,cm)=>assert.ok(Math.abs(d-cm)<1,d+' vs '+cm);

test('dual is strictly opt-in and preserves primary measurements and photon counts',()=>{
  for(const noise of [true,false]){
    const cfg={quality:true,keepZones:true,noise},objects=mixed(200);
    const plain=sense(objects,{...cfg,dual:1})(c,3);
    const {secondary,secondarySignal,...primary}=sense(objects,cfg)(c,3);
    assert.deepEqual(primary,plain);
    for(const a of [secondary,secondarySignal]){
      assert.ok(a instanceof Float32Array&&a.length===64&&a[27]>0);
    }
    assert.deepEqual(project(primary,c),project(plain,c));
  }
});

test('second echo can be nearer or farther; projection uses axial depth',()=>{
  for(const [rho,first,second] of [[.5,100,200],[.04,200,100]]){
    const raw=sense(mixed(200,rho))(c,2);
    assert.ok(!('signal' in raw)&&!('zones' in raw));
    near(raw.depth[27],first);
    near(raw.secondary[27],second);
    const frame=project({t:raw.t,depth:raw.secondary},c);
    assert.equal(frame.points.length,8);
    near(frame.points[3][2],second);
  }
});

test('gate each range independently: a bright out-of-range peak may mask a valid return',()=>{
  const masked=sense(mixed(410,.02),{quality:true})(c,0);
  assert.equal(masked.depth[27],0);
  assert.equal(masked.signal[27],0);
  near(masked.secondary[27],100);
  assert.ok(masked.secondarySignal[27]>0);
  assert.equal(sense(mixed(410))(c,0).secondary[27],0);
});

test('no forced split for weak returns, unresolved pairs or complete occlusion',()=>{
  for(const boxes of [mixed(200,.001),mixed(124),[panel(90),panel(200)],[]]){
    const sensor=sense(boxes);
    const raw=sensor(c,0);
    assert.ok(raw.secondary.every(x=>x===0)&&raw.secondarySignal.every(x=>x===0));
    raw.secondary.fill(1);raw.secondarySignal.fill(1);
    const repeat=sensor(c,0);
    assert.ok(repeat.secondary.every(x=>x===0)&&repeat.secondarySignal.every(x=>x===0));
  }
});
