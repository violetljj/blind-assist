import test from 'node:test';
import assert from 'node:assert/strict';
import {train} from './learn.mjs';
import {probability} from './trees.mjs';
import {surfaces,fields,extras} from './surfaces.mjs';
import {decide,level,fastPoint,ribbon} from './ribbon.mjs';
import {defaults} from '../run.mjs';
import {fresh} from '../occupancy/fresh.mjs';
import {capture,replay} from './stream.mjs';

test('tree fit learns interaction, serializes exactly and repeats',()=>{
  const xs=Float32Array.from({length:800},(_,i)=>i%2);
  const ys=Float32Array.from(xs,(_,i)=>(i%6)>1?1:0);
  const labels=xs.map((x,i)=>Number(x!==ys[i]));
  const fit=()=>train([xs,ys],labels,xs.map(()=>1),{rounds:20,depth:3});
  const a=fit(),b=JSON.parse(JSON.stringify(fit()));
  assert.deepEqual(a,b);
  for(let i=0;i<xs.length;i++){
    const p=probability(a.trees,[xs[i],ys[i]]);
    assert.equal(+(p>.5),labels[i]);
  }
});

test('segmented sweep respects holes; signal is strictly optional',()=>{
  const p={x:0,s:0,lean:0,duck:0,t:0};
  const frame=(ids,points)=>{
    const depth=Array(64).fill(0);
    for(const i of ids)depth[i]=135;
    return {views:[{fov:45,depth,get signal(){throw Error('signal leak')}}],points,t:0};
  };
  const make=f=>surfaces(defaults)(p,f);
  const gap=make(frame([2,5],[[-18,163,127],[18,163,127]]));
  const joined=make(frame([3,4],[[-7,163,127],[7,163,127]]));
  assert.equal(gap.length,2);
  assert.equal(joined.length,1);
  assert.ok(joined[0].d<joined[0].pt);
  assert.equal(joined[0].inputs.length,fields.length);
});

test('independent p1 cannot be vetoed in locked mode; ranker blind to extra fields',()=>{
  const scene=fresh[8],r=capture(scene,{kind:'walk',seed:73,wearSeed:181,offset:2,ambient:5,rho:.5});
  const obs=replay(scene,r,'imu'),a=fastPoint(obs.calibration);
  const model={names:fields,quality:false,trees:[-4]};
  const b=ribbon(obs.calibration,model,{cut:.5,horizon:1.15,guard:'locked'});
  const c=surfaces(obs.calibration,true);
  let fired=0;
  for(const {p,f} of obs.ticks){
    const raw=a(p,f),final=b(p,f);
    assert.equal(level(final),level(raw));
    if(level(raw)>=.45)fired++;
    if(f)assert.throws(()=>c(p,f),/signal/i);
  }
  assert.ok(fired>0);
  const richer=surfaces(obs.calibration,true);
  for(const {p,f} of replay(scene,r,'imu',true).ticks)
    for(const q of richer(p,f))assert.equal(q.inputs.length,fields.length+extras.length);
});

test('a deep immediate point survives a negative model; ambiguous point can be vetoed',()=>{
  const state={fast:{left:1,right:0},options:[],corroboration:0};
  const run=(d,guard)=>level(decide({},{...state,point:{d,ttc:.95}},{guard,cut:.6,horizon:1.15}));
  assert.equal(run(-5,'core'),1);
  assert.equal(run(-.1,'core'),0);
  assert.equal(run(-.1,'locked'),1);
});
