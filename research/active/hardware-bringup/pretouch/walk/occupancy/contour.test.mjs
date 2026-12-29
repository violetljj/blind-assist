import test from 'node:test';
import assert from 'node:assert/strict';
import {contour} from './contour.mjs';

const cfg={height:176,hold:850,delay:100,speed:160};
const pose=t=>({t,s:cfg.speed*t,x:0,duck:0,lean:0});
const peak=v=>Math.max(v.left,v.right);
function packet(t,indices,d=145,s=16){
  const step=Math.tan(Math.PI/8)/4,points=[],depth=new Float32Array(64);
  for(const k of indices){
    depth[k]=d;
    points.push([(k%8-3.5)*step*d,135+(3.5-Math.floor(k/8))*step*d,s+d]);
  }
  return {t,points,views:[{cols:8,rows:8,fov:45,vfov:45,pitch:0,s,depth}]};
}

test('same-depth adjacent zones span the head centre; an open portal stays open',()=>{
  for(const mode of ['full','raw']){
    const beam=contour(cfg,mode)(pose(.1),packet(0,[10,11,12,13]));
    assert.equal(beam.part,'head');
    assert.equal(beam.source[0],0);
    assert.ok(peak(beam)>=.45);
    // All six tiles are in one connected component; a filled box would alarm.
    const portal=contour(cfg,mode)(pose(.1),packet(0,[2,3,4,5,10,13]));
    assert.ok(peak(portal)<.45);
    const split=contour(cfg,mode)(pose(.1),packet(0,[10,13]));
    assert.ok(peak(split)<.45);
  }
});

test('distinct captures revise a boundary without rewinding already delivered results',()=>{
  const full=contour(cfg),raw=contour(cfg,'raw');
  const first=packet(0,[11,12]),next=packet(1/15,[11,12],145-160/15,16+160/15);
  const a=full(pose(.1),first),before=structuredClone(a);
  assert.deepEqual(raw(pose(.1),first),a);
  const b=full(pose(1/6),next),unadjusted=raw(pose(1/6),next);
  assert.equal(b.captured,next.t);
  assert.notEqual(b.source[1],unadjusted.source[1]);
  assert.deepEqual(a,before);
});

test('routing has no hidden access to histograms, stale packets, or future packets',()=>{
  const f=packet(0,[11,12]);
  Object.defineProperty(f.views[0],'zones',{get(){throw Error('histogram')}});
  const invalid=t=>({t,get views(){throw Error('invalid data')}});
  const receive=contour(cfg);
  assert.equal(peak(receive(pose(.01),invalid(1))),0);
  const a=receive(pose(.1),f);
  assert.ok(peak(a)>=.45);
  assert.deepEqual(a,receive(pose(.1),invalid(0)));
  const noEcho=receive(pose(.2),packet(1/15,[]));
  assert.equal(noEcho.captured,f.t);
  assert.equal(peak(receive(pose(2),null)),0);
});

test('a narrow object remains measurable; mirroring reverses alarm side',()=>{
  const l=contour(cfg)(pose(.1),packet(0,[11]));
  const r=contour(cfg)(pose(.1),packet(0,[12]));
  assert.ok(l.left>l.right&&r.right>r.left);
  assert.equal(l.left,r.right);
  assert.equal(l.source[0],-r.source[0]);
  assert.throws(()=>contour(cfg,'future'));
});
