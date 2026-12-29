import test from 'node:test';
import assert from 'node:assert/strict';
import {marker,markerReceiver,locate} from './marker.mjs';
import {images,blocked} from './marker-camera.mjs';
import {gait} from './gait.mjs';

const staticRig={name:'ideal',unit:{kind:'static',wearSeed:567,offset:0}};
function track(n=90,lean=0,yaw=0){
  return Array.from({length:n},(_,i)=>({t:i/60,lean,x:0,duck:0,pitch:0,roll:0,yaw}));
}

test('two points remove most of the apparent motion during a pure turn',()=>{
  for(const yaw of [-45,45]){
    const poses=track(30,0,yaw);
    const {packets,zero}=images(poses,3,staticRig),f=packets[0];
    const offset=markerReceiver(zero,{useYaw:false}).tick(0,f).cm;
    assert.ok(Math.abs(offset-10.5*Math.sin(yaw*Math.PI/180))<.15);
    assert.ok(Math.abs(marker(poses,3,staticRig).at(-1).cm)<.1);
    assert.equal(locate(f),locate({...f,spots:f.spots.slice().reverse()}));
    assert.equal(locate({...f,spots:[f.spots[0]]}),null);
    assert.equal(locate({...f,spots:f.spots.concat([[159,105]])}),null);
    assert.equal(locate({...f,spots:[[101,31],[103,32]]}),null);
  }
});

test('horizontal movement without rotation; one hidden dot cannot measure heading',()=>{
  for(const x of [-7,7]){
    const r=marker(track(18,x),9,staticRig).at(-1);
    assert.ok(r.ok&&Math.abs(r.cm-x)<.18);
  }
  const stats={},poses=track(18,0,65);
  images(poses,3,staticRig,stats);
  assert.ok(stats.face>0);
  assert.ok(marker(poses,3,staticRig).every(v=>!v.ok&&v.cm===0));
  assert.equal(blocked([0,0,0],[3,0,0],[2,0,0],[.5,1,1]),true);
  assert.equal(blocked([0,0,0],[3,0,0],[4,0,0],[.5,1,1]),false);
});

test('centroid-only receiver respects arrival, rejects expired support and reverts to zero',()=>{
  const {packets,zero}=images(track(30,6),3,staticRig);
  assert.deepEqual(Object.keys(packets[0]).sort(),['arrival','orientation','spots','t']);
  const f={...packets[0],arrival:.1},s=markerReceiver(zero);
  assert.throws(()=>s.tick(.09,f));
  assert.equal(s.tick(.1,f).ok,true);
  assert.throws(()=>s.tick(.11,f));
  assert.equal(s.tick(.2).ok,true);
  assert.deepEqual(s.tick(.25),{ok:false,cm:0,age:.25});
  assert.equal(s.tick(.30,{...packets[1],arrival:.3}).ok,false);
  assert.equal(s.tick(.34,packets[5]).ok,true);
  assert.equal(markerReceiver([]).anchor,null);
});

test('marker traces use no future pose; camera packet loss and jitter remain paired',()=>{
  const seq=gait(track(146),417,'mixed');
  for(const profile of ['normal','stress']){
    const n=85,a=marker(seq,919,profile),b=marker(seq.slice(0,n),919,profile);
    assert.deepEqual(a.slice(0,n),b);
    assert.ok(a.slice(0,4).every(r=>!r.ok));
    assert.ok(a.every(v=>Number.isFinite(v.cm)&&Math.abs(v.cm)<=13&&(!v.ok||v.age<=13/60+1e-8)));
    const altered=seq.map((p,i)=>i<n?p:{...p,lean:8,duck:5,x:12,yaw:39});
    const after=marker(altered,919,profile);
    assert.deepEqual(after.slice(0,n),b);
    const delivery=list=>images(list,919,profile).packets.map(r=>r.arrival);
    assert.deepEqual(delivery(seq),delivery(altered));
  }
  assert.throws(()=>marker(seq,1,'bad'));
  assert.throws(()=>marker(seq.slice(1),1));
});
