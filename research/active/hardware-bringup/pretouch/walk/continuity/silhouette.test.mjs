import test from 'node:test';
import assert from 'node:assert/strict';
import {silhouetteBus,view} from './silhouette-camera.mjs';
import {edges,receiver} from './silhouette-reader.mjs';
import {silhouette,replaySilhouette} from './silhouette.mjs';

const unit={kind:'static',wearSeed:451,offset:4};
const motion=(n,lean=0,yaw=0)=>Array.from({length:n},(_,i)=>
  ({t:i/60,x:0,duck:0,lean,yaw,pitch:0,roll:0}));

test('no markers: translating the head and looking sideways have distinct outputs',()=>{
  for(const sign of [-1,1]){
    const look=silhouette(motion(31,0,35*sign),641,{unit});
    const shift=silhouette(motion(31,7*sign),641,{unit});
    assert.ok(look.ok.at(-1)&&shift.ok.at(-1));
    assert.ok(Math.abs(look.cm.at(-1))<2);
    assert.ok(Math.abs(shift.cm.at(-1)-sign*7)<2);
  }
});

test('only pixels, chest angles and packet clocks reach a reproducible receiver',()=>{
  const track=motion(60,5);
  const bus=silhouetteBus(track,54,{unit});
  assert.equal(bus.zero.length,5);
  for(const p of bus.packets){
    assert.deepEqual(Object.keys(p).sort(),['arrival','orientation','pixels','t']);
    assert.deepEqual(Object.keys(p.orientation).sort(),['pitch','roll','yaw']);
    assert.equal(p.pixels.length,view.w*view.h);
    assert.ok([4,5].includes(Math.round((p.arrival-p.t)*60)));
    assert.ok(Math.abs(15*p.t-Math.round(15*p.t))<1e-8);
  }
  const result=replaySilhouette(bus,60);
  assert.deepEqual(result,silhouette(track,54,{unit}));
  const pre=Math.ceil(60*bus.packets[0].arrival-1e-8);
  assert.deepEqual(result.cm.slice(0,pre),Array(pre).fill(0));
  assert.ok(result.ok[pre]);
  assert.ok(result.cm[pre]>2);
});

test('blank, invalid, stale or unsent frames cannot supply fresh evidence',()=>{
  const {zero,packets:[p]}=silhouetteBus(motion(8,5),54,{unit});
  const blank={...p,pixels:new Uint8Array(view.w*view.h).fill(112)};
  assert.equal(edges(blank),null);
  assert.throws(()=>edges({...p,pixels:new Uint8Array(7)}),/packet/);
  const {tick}=receiver(zero);
  assert.throws(()=>tick(p.arrival-.01,p),/Early/);
  assert.ok(tick(p.arrival,p).ok);
  assert.throws(()=>tick(p.arrival+.001,p),/repeated/);
  assert.equal(tick(.31).ok,false);
  assert.equal(tick(.51).cm,0);
  assert.equal(tick(.6,{...blank,t:.5,arrival:.6}).ok,false);
  assert.throws(()=>tick(.59),/clock/);
});

test('whether the future head turns or the lens slides cannot affect the prefix',()=>{
  const poses=motion(80),base=silhouetteBus(poses,600,{unit});
  const perturbed=silhouetteBus(poses.map(p=>p.t>.4?{...p,lean:6,yaw:25}:p),600,{unit,railX:2});
  assert.deepEqual(perturbed.zero,base.zero);
  const early=b=>b.packets.filter(p=>p.t<=.4);
  assert.deepEqual(early(perturbed),early(base));
  assert.deepEqual(replaySilhouette(perturbed,29),replaySilhouette(base,29));
  assert.notDeepEqual(perturbed.packets.at(-1).pixels,base.packets.at(-1).pixels);
});

test('hard imagery changes the raster, not the delivery schedule or measured angles',()=>{
  const poses=motion(35,-3),noisy={kind:'rough',wearSeed:415,offset:4};
  const a=silhouetteBus(poses,27,{unit:noisy}),b=silhouetteBus(poses,27,{unit:noisy,condition:'hard'});
  assert.deepEqual(a.zero,b.zero);
  const times=bus=>bus.packets.map(({pixels,...p})=>p);
  assert.deepEqual(times(a),times(b));
  assert.notDeepEqual(a.packets[0].pixels,b.packets[0].pixels);
  assert.throws(()=>silhouetteBus(poses,27,{condition:'unknown'}),/configuration/);
  assert.throws(()=>silhouetteBus(poses.slice(1),27,{}),/60 Hz/);
});
