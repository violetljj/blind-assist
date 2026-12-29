import {test} from 'node:test';
import assert from 'node:assert/strict';
import {thin} from './thin.mjs';
import {thinSignal} from './thin-signal.mjs';

const cfg={height:176,speed:120,delay:33};
const quiet=Object.freeze({left:0,right:0,source:null,part:null,captured:null});
const pose=i=>({t:i/60,s:(i-2)*2,x:0,duck:0,lean:0,rate:130});
function packet(i,points=[[12],[23]]){
  const depth=Array(64).fill(0);
  const world=points.map(([x,y=162.5,s=122],k)=>{
    depth[20+k]=s-16-2*i;
    return Object.freeze([x,y,s]);
  });
  return {t:i/60,views:[{depth,fov:45}],points:world};
}

test('independent primary measurements are required and support is a measured point',()=>{
  const step=thin(cfg),one=packet(0,[[14]]),two=packet(4,[[13]]);
  assert.equal(step(pose(2),one,quiet),quiet);
  assert.equal(step(pose(3),one,quiet),quiet);
  assert.equal(step(pose(4),null,quiet),quiet);
  const v=step(pose(6),two,quiet);
  assert.equal(v.source,two.points[0]);
  assert.equal(v.captured,two.t);
  assert.equal(v.left,0);assert.ok(v.right>=.45);
  assert.equal(step(pose(9),null,quiet),v);
  assert.equal(step(pose(10),null,quiet),quiet);
  assert.equal(thin(cfg,{variant:'single'})(pose(2),one,quiet).source,one.points[0]);
});

test('only a live edge can fill silence, a granted alert is never replaced',()=>{
  const f=packet(0);
  const direct={left:.45,right:0,source:[-2,160,120],part:'head',captured:0};
  assert.equal(thin(cfg)(pose(2),f,direct),direct);
  assert.equal(thin(cfg)(pose(1),f,quiet),quiet);
  assert.equal(thin(cfg)(pose(9),f,quiet),quiet);
  const held=thin(cfg);
  assert.equal(held(pose(2),f,quiet).source,f.points[0]);
  assert.equal(held({...pose(3),lean:2},null,quiet),quiet);
  const opposite=packet(0,[[-12],[-23]]);
  assert.ok(thin(cfg)(pose(2),opposite,quiet).left>=.45);
  const mixed=packet(0,[[12]]);
  mixed.views[0].secondary=mixed.views[0].depth.slice();
  mixed.points.push([23,162.5,122]);
  assert.equal(thin(cfg)(pose(2),mixed,quiet),quiet);
});

test('do not bridge arms, promote a foreground shadow or backfill a broad wall',()=>{
  for(const extra of [[-14],[20,162.5,89],[12,175]]){
    const f=packet(0,[[12],[23],extra]);
    assert.equal(thin(cfg)(pose(2),f,quiet),quiet);
    assert.equal(thin(cfg,{variant:'bare'})(pose(2),f,quiet).source,f.points[0]);
  }
  for(const points of [[[18],[29]],[[12,175],[23,175]],[[12,162.5,90],[23,162.5,90]]]){
    assert.equal(thin(cfg)(pose(2),packet(0,points),quiet),quiet);
  }
});

test('do not relabel a well-established surface as a new, faint return',()=>{
  const step=thin(cfg);
  for(let i=0;i<=36;i+=4){
    const points=[[13,162.5,194],[26,162.5,194]];
    assert.equal(step(pose(i+2),packet(i,points),quiet),quiet);
  }
  assert.throws(()=>thin(cfg,{variant:'typo'}));
});

test('the optional ratio gate never borrows strength from another frame',()=>{
  const f=packet(0),step=thinSignal(cfg);
  assert.throws(()=>step(pose(2),f,quiet),/signals/);
  const sig=f.views[0].signal=Array(64).fill(0);
  sig[20]=79;sig[21]=100;
  assert.equal(step(pose(2),f,quiet),quiet);
  assert.equal(step(pose(3),null,quiet),quiet);
  const next=packet(4);
  next.views[0].signal=sig.slice();next.views[0].signal[20]=80;
  const raw={...quiet,right:.5,source:[1,160,89],captured:0};
  assert.equal(step(pose(6),next,raw),raw);
  const answer=step(pose(7),null,quiet);
  assert.equal(answer.source,next.points[0]);
  assert.equal(answer.captured,next.t);
  assert.equal(step(pose(10),null,quiet),quiet);
});

test('a side near miss can still trigger if the measured centre lies within half a cell',()=>{
  // At 106 cm, a zone is almost 11 cm wide. A slab starting at x=14
  // can occupy the outer edge of x=12 without reaching the x=10 head.
  const step=thin(cfg),f=packet(0);
  const v=step(pose(2),f,quiet);
  assert.equal(v.source[0],12);
  assert.ok(v.right>=.45);
});
