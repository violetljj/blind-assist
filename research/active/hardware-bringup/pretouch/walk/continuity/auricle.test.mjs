import test from 'node:test';
import assert from 'node:assert/strict';
import {auricle,earReceiver,replayEar} from './auricle.mjs';
import {project,earBus,scout} from './auricle-rig.mjs';
import {inertialTrack} from '../sweep/imu.mjs';

const lens=inertialTrack('static',1,4).at(0);
const marks=[[-10.5,-5,3],[10.5,-5,3]];
const packet=(lean,yaw=0,t=0)=>({
  t,arrival:t,orientation:{pitch:10,roll:0,yaw:0},spots:project({lean,yaw},lens,marks)
});
const zero=Array.from({length:5},()=>packet(0));
const track=Array.from({length:96},(_,j)=>({t:j/60,x:0,duck:0,lean:Math.min(5,j/8),
  yaw:25*Math.sin(j/24),roll:0,pitch:0}));
const unit={kind:'walk',wearSeed:31,offset:4};

test('the camera often sees just one clip, and cannot see through the face',()=>{
  assert.deepEqual(scout(),{ear:{n:135,both:37,one:74,neither:24},
    clip:{n:135,both:77,one:50,neither:8},jaw:{n:135,both:109,one:26,neither:0}});
  assert.deepEqual(project({lean:0},lens,[[0,0,0],[0,-8.2,6.6]]),[]);
});

test('anonymous pair rejects pure yaw as a lateral cue in the nominal plane',()=>{
  for(const lean of [-4,0,4])for(const yaw of [-30,0,30]){
    const p=packet(lean,yaw);
    p.spots.reverse();
    const sample=earReceiver(zero).tick(0,p);
    assert.ok(sample.ok&&Math.abs(sample.cm-lean)<1e-8);
  }
});

test('lone central point has ambiguous side without recent history',()=>{
  for(const d of [-1,1]){
    const spot=packet(d*8,d*25,.1);
    assert.equal(spot.spots.length,1);
    assert.equal(earReceiver(zero).tick(.1,spot).ok,false);
    const {tick}=earReceiver(zero);
    tick(0,packet(5*d));
    const held=tick(.1,spot);
    assert.ok(held.ok&&Math.abs(held.cm-8*d)<1);
    assert.equal(tick(.33).ok,false);
    assert.equal(tick(.61).cm,0);
    assert.equal(tick(.7,packet(d*8,d*25,.7)).ok,false);
    assert.equal(earReceiver(zero.slice(0,2)).calibrated,false);
  }
});

test('equal clip translation can still hide opposite head offsets',()=>{
  const shifted=lean=>project({lean},lens,marks.map(([x,y,z])=>[x-lean,y,z]));
  assert.equal(shifted(1).length,2);
  assert.deepEqual(shifted(1),shifted(-1));
});

test('single-point ablation; late or invalid packets cannot contribute',()=>{
  const p=packet(2);
  p.spots.pop();
  assert.equal(earReceiver(zero,{single:false}).tick(0,p).ok,false);
  assert.equal(earReceiver(zero).tick(0,p).ok,true);
  const {tick}=earReceiver(zero);
  assert.throws(()=>tick(0,{...p,arrival:.1}),/clock/);
  assert.throws(()=>tick(0,{...p,spots:[[1,NaN]]}),/pixel/);
  assert.equal(tick(.35,p).ok,false);
  assert.throws(()=>tick(.4,p),/clock/);
  assert.throws(()=>tick(.35),/tick/);
});

test('raster replay uses only released spots and measured angles',()=>{
  for(const condition of ['room','hard']){
    const options={unit,condition};
    const bus=earBus(track,301,options),n=track.length;
    for(const p of bus.packets){
      assert.deepEqual(Object.keys(p).sort(),['arrival','orientation','spots','t']);
      assert.ok([4,5].includes(Math.round(60*(p.arrival-p.t))));
      assert.deepEqual(Object.keys(p.orientation).sort(),['pitch','roll','yaw']);
      assert.ok(p.spots.every(a=>a.length===2&&a.every(Number.isFinite)));
    }
    const result=replayEar(bus,n),prefix=auricle(track.slice(0,54),301,options);
    assert.deepEqual(prefix,{cm:result.cm.slice(0,54),ok:result.ok.slice(0,54)});
    assert.ok(result.cm.every(x=>Number.isFinite(x)&&Math.abs(x)<=13));
    assert.ok(result.ok.slice(0,4).every(x=>!x));
    assert.ok(result.ok.some(Boolean));
  }
});
