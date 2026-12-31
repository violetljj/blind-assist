import test from 'node:test';
import assert from 'node:assert/strict';
import {tracks} from './tracks.mjs';

// Tiny constructed packets, independent of the route and ToF simulator.
// Three bins per frame of axial progress, two horizontal neighbours.
const profile={hz:10,exposure:22,slots:Array(64).fill(3)};
const step=Math.tan(Math.PI/8)/4;
const scale=299792458*1e-7*.25/2/Math.hypot(1,.5*step,.5*step);
function packet(j,{gain=2.6,pitch=0,advance=3*scale,row=3,skew=0}={}){
  const counts=new Float32Array(576).fill(.2),k=24-3*j;
  for(const c of [3,4])counts[((row-1)*6+c-1)*32+k+(c===3?skew:0)]+=gain;
  return {t:.1*(j+1),depth:new Float32Array(64),counts,ambient:.2,pose:{s:j*advance},
    attitude:{roll:0,pitch,yaw:0}};
}
const feed=(read,make)=>[0,1,2,3].map(j=>read(make(j)).length);

test('a coherent weak pair surfaces only when enough causal evidence has arrived',()=>{
  const read=tracks(profile);
  for(const j of [0,1,2]){
    const source=packet(j);
    assert.deepEqual(read(source),[]);
    // A peripheral DMA buffer is allowed to be immediately recycled.
    source.counts.fill(0);source.depth.fill(110);source.pose.s=-40;
  }
  const output=read(packet(3));
  assert.equal(output.length,6);
  assert.deepEqual([output[0],output[3]],[27,28]);
  for(const i of [0,3]){
    assert.ok(Math.abs(output[i+1]-31.5*scale)<1e-5);
    assert.ok(Math.abs(output[i+2]-2.6)<1e-5);
  }
  assert.deepEqual(read(packet(4,{gain:0})),[]);
  assert.deepEqual(feed(tracks(profile,{frames:3}),packet),[0,0,0,0]);
  assert.equal(tracks(profile,{frames:1})(packet(0,{gain:24})).length,6);
});

test('a speed residual must align all samples in the same direction',()=>{
  const slow=j=>packet(j,{advance:3*scale-4});
  assert.deepEqual(feed(tracks(profile,{spread:0}),slow),[0,0,0,0]);
  assert.deepEqual(feed(tracks(profile),slow),[0,0,0,6]);
  assert.deepEqual(feed(tracks(profile),j=>packet(j,{advance:0})),[0,0,0,0]);
});

test('measured pitch can carry an aligned pair across rows',()=>{
  const rows=correct=>j=>j<2?packet(j,{row:2,pitch:correct?-6:0}):packet(j);
  assert.deepEqual(feed(tracks(profile),rows(true)),[0,0,0,6]);
  assert.deepEqual(feed(tracks(profile),rows(false)),[0,0,0,0]);
});

test('saturated adjacent evidence cannot fill a blank zone',()=>{
  const read=tracks(profile);
  for(let j=0;j<6;j++){
    const p=packet(j,{gain:28});
    p.counts.fill(.2,14*32,15*32);
    assert.deepEqual(read(p),[]);
  }
});

test('the earlier slot sees a farther range than its later neighbour',()=>{
  const slots=profile.slots.slice();
  slots[27]=0;
  const skew=j=>packet(j,{skew:2});
  assert.deepEqual(feed(tracks({...profile,slots},{spread:0}),skew),[0,0,0,6]);
  assert.deepEqual(feed(tracks(profile,{spread:0}),skew),[0,0,0,0]);
});

test('a strong primary must not lend its past evidence to a weak foreground',()=>{
  const read=tracks(profile);
  for(const j of [0,1,2]){
    const p=packet(j,{gain:18});
    p.depth[27]=p.depth[28]=(40.5-3*j)*scale;
    assert.deepEqual(read(p),[]);
  }
  assert.deepEqual(read(packet(3)),[]);
});

test('a skipped frame clears history and malformed input is rejected',()=>{
  assert.throws(()=>tracks(profile,{frames:0}));
  assert.throws(()=>tracks(profile,{spread:Infinity}));
  assert.throws(()=>tracks({...profile,slots:[3]}));
  const read=tracks(profile);
  for(const j of [0,1,2])read(packet(j));
  assert.throws(()=>read(packet(2)));
  assert.throws(()=>read({...packet(3),counts:new Float32Array(575)}));
  assert.throws(()=>read({...packet(3),ambient:-1}));
  assert.throws(()=>read({...packet(3),attitude:{pitch:NaN}}));
  const invalid=packet(3);
  invalid.counts[123]=Infinity;
  assert.throws(()=>read(invalid));
  const gap=packet(3);gap.t+=.2;
  assert.deepEqual(read(gap),[]);
});
