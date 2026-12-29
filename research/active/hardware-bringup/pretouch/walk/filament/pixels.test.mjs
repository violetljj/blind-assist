import test from 'node:test';
import assert from 'node:assert/strict';
import {thresholdReader,extractSpots,meanRim} from './pixels.mjs';
import {pixelMarker,raster,pixelBuses} from './pixels-camera.mjs';
import {match} from './pixels-bench.mjs';
import {markerReceiver,locate} from './marker.mjs';

const two=[[110.5,120.5],[210.5,120.5]];
const qvga=new Uint8Array(320*240);
test('independent grayscale extractor finds a clean pair of passive dots and rejects constant images',()=>{
  const {buffer,truth}=raster(two,481,'clean');
  const fixed=thresholdReader();
  for(const detect of [fixed,meanRim,extractSpots]){
    assert.equal(detect.length,1);
    assert.throws(()=>detect(new Uint8Array(160*120)));
    assert.throws(()=>detect(new Float32Array(320*240)));
    for(const value of [0,128,255])assert.deepEqual(detect(qvga.fill(value)),[]);
    const raw=buffer.slice();
    assert.ok(match(detect(raw),truth));
    assert.deepEqual(raw,buffer);
  }
});

test('extra dots remain ambiguous, physically identical impostors cannot be ruled out',()=>{
  const orientation={roll:0,yaw:0,pitch:6};
  const stamped=centres=>extractSpots(raster(centres,481,'clean').buffer);
  const spots=stamped([...two,[162.5,134.5]]);
  assert.equal(spots.length,3);
  assert.equal(locate({orientation,spots}),null);
  const one=stamped([two[0]]);
  assert.equal(one.length,1);
  assert.equal(locate({orientation,spots:one}),null);
  const fake=stamped([two[0],[196.5,120.5]]);
  assert.ok(!match(fake,[two[0]]));
  assert.ok(Number.isFinite(locate({orientation,spots:fake})));
});

test('pixel stream is prefix stable and a rejected frame cannot forge a new measurement',()=>{
  const poses=Array.from({length:65},(_,i)=>({t:i/60,x:0,duck:0,lean:i<36?0:6,yaw:0,roll:0,pitch:0}));
  const profile={name:'normal',light:'clean',unit:{kind:'static',wearSeed:57,offset:0}};
  const seed=7141,n=36;
  const stream=pixelMarker(poses,seed,profile);
  assert.deepEqual(stream.slice(0,n),pixelMarker(poses.slice(0,n),seed,profile));
  assert.ok(stream.slice(0,4).every(r=>!r.ok));
  assert.ok(stream.at(-1).ok&&Math.abs(stream.at(-1).cm-6)<1);
  const [bus]=pixelBuses(poses.slice(0,n),seed,profile,[extractSpots]);
  const receiver=markerReceiver(bus.zero);
  const f=bus.packets.find(r=>locate(r)!==null);
  assert.ok(receiver.tick(f.arrival,f).ok);
  const t=f.arrival+.3;
  const failed=receiver.tick(t,{t,arrival:t,orientation:f.orientation,spots:[]});
  assert.ok(!failed.ok&&failed.cm===0);
});
