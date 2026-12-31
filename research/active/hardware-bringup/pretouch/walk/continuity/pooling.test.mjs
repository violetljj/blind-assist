import test from 'node:test';
import assert from 'node:assert/strict';
import {pooling} from './pooling.mjs';import {validate} from '../filament/shoot.mjs';
import {compactReader,layouts} from '../filament/transport.mjs';
const profile=validate({hz:10,pitch:10,exposure:22,weak:'tile'});
const cm=299792458e-7*.25/2,step=Math.tan(Math.PI/8)/4;
function packet(t,d,amplitude=8,columns=[2,3,4],row=2){
  const counts=new Float32Array(576).fill(10),depth=new Float32Array(64);
  for(const x of columns){
    const z=row*8+x,lag=(3-profile.slots[z])*.023+.011;
    const scale=cm/Math.hypot(1,(x-3.5)*step,(row-3.5)*step);
    const k=(d+120*lag)/scale-16.5;
    const index=((row-1)*6+x-1)*32;
    for(let i=0;i<32;i++)counts[index+i]+=Math.round(amplitude*Math.exp(-.5*((i-k)/1.5)**2));
  }
  return {t,depth,counts,ambient:10,attitude:{pitch:0,yaw:0,roll:0}};
}

const line=()=>[packet(.1,145,4),packet(.2,133,4),packet(.3,121,4)];
const zones=a=>a.filter((_,i)=>i%3===0);

test('weak horizontal packet crosses only on the third aligned exposure',()=>{
  const inputs=line(),coherent=pooling(profile);
  for(const read of [compactReader(profile,layouts.trim),pooling(profile,{frames:1}),
    pooling(profile,{frames:2})])assert.deepEqual(inputs.map(read),[[],[],[]]);
  assert.deepEqual(coherent(inputs[0]),[]);
  assert.deepEqual(coherent(inputs[1]),[]);
  const out=coherent(inputs[2]);
  assert.deepEqual(zones(out),[18,19,20]);
  for(let i=0;i<out.length;i+=3){
    const d=121+120*((3-profile.slots[out[i]])*.023+.011);
    assert.ok(Math.abs(d-out[i+1])<1);
    assert.ok(out[i+2]>0);
  }
  assert.deepEqual(coherent(packet(.4,109,0)),[]);
});

test('a shorter prefix can trigger and a disappearing endpoint is never filled in',()=>{
  const read=pooling(profile,{frames:4});
  assert.deepEqual(read(packet(.1,145,5)),[]);
  assert.deepEqual(zones(read(packet(.2,133,5))),[18,19,20]);
  assert.deepEqual(read(packet(.3,121,5,[2,4])),[]);
  const isolated=pooling(profile);
  for(let i=0;i<4;i++)assert.deepEqual(isolated(packet(.1+i*.1,145-12*i,50,[3])),[]);
});

test('reject a bright old surface, a reversed sequence and a gap',()=>{
  const bright=pooling(profile);
  assert.ok(bright(packet(.1,145,17)).length>0);
  assert.deepEqual(bright(packet(.2,133,4)),[]);
  assert.deepEqual(bright(packet(.3,121,4)),[]);
  const reverse=pooling(profile),gap=pooling(profile);
  assert.deepEqual([packet(.1,109,4),packet(.2,121,4),packet(.3,133,4)].map(reverse),[[],[],[]]);
  assert.deepEqual([packet(.1,145,4),packet(.2,133,4),packet(.4,121,4)].map(gap),[[],[],[]]);
});

test('no overlap with a nearby main depth, no retention of caller buffers',()=>{
  const inputs=line(),read=pooling(profile);
  for(const p of inputs.slice(0,2)){
    assert.deepEqual(read(p),[]);
    p.counts.fill(0);
  }
  inputs[2].depth[19]=135;
  assert.deepEqual(zones(read(inputs[2])),[18,20]);
});

test('measured pitch can align one older row without searching for its brightest neighbour',()=>{
  const a=pooling(profile),b=pooling(profile);
  const packets=[packet(.1,145,4,[2,3,4],3),packet(.2,133,4,[2,3,4],3),packet(.3,121,4)];
  const calibrated=packets.map((p,i)=>a({...p,attitude:{pitch:i===2?0:4}}));
  assert.deepEqual(zones(calibrated[2]),[18,19,20]);
  assert.deepEqual(packets.map(b),[[],[],[]]);
});

test('validate packet before advancing the clock',()=>{
  for(const frames of [0,2.5,5])assert.throws(()=>pooling(profile,{frames}));
  assert.throws(()=>pooling(profile,{cut:NaN}));
  const p=packet(.1,145,4),read=pooling(profile);
  assert.throws(()=>read({...p,counts:p.counts.subarray(1)}));
  assert.throws(()=>read({...p,depth:p.depth.subarray(1)}));
  assert.throws(()=>read({...p,ambient:-1}));
  assert.throws(()=>read({...p,attitude:{roll:Infinity}}));
  assert.throws(()=>read({...p,counts:p.counts.slice().fill(NaN)}));
  assert.deepEqual(read(p),[]);
  assert.throws(()=>read(p));
  assert.throws(()=>read({...p,t:.05}));
});
