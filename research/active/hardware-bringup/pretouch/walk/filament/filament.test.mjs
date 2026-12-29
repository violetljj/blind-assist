import {test} from 'node:test';
import assert from 'node:assert/strict';
import {schema} from '../sweep/surfaces.mjs';
import {capsule,intersect,gap} from '../sweep/capsule.mjs';
import {createOptical} from '../sweep/optical.mjs';
import {cases} from './cases.mjs';
import {course,assignWire} from './wires.mjs';
import {render} from './capture.mjs';
import {optics} from './profiles.mjs';
import {validate} from './shoot.mjs';
import {stripe} from './stripe.mjs';
import {assistance} from './channel.mjs';
import {parity} from './parity.mjs';
import {band,bandReader,compactSize} from './weak.mjs';
import {chooseDepth} from './flow.mjs';
import {folded,foldGeometry,foldReader} from './fold.mjs';
import {uncertain} from './status.mjs';
import {positions,supplement} from './supplement.mjs';

const equal=(a,b)=>assert.ok(Math.abs(a-b)<1e-6,a+' != '+b);
const model={names:schema().fields,trees:[0]};
const pilot=cases('pilot',['rod'])[0];
const opt=optics('far.arc.tile'),record=render(pilot,opt);
const plain={x:0,y:0,s:0,t:0};
test('round surface, end cap, oblique incidence, pass-by and opaque blanking',()=>{
  const obj=capsule([-8,0,100],[12,0,100],2,.72);
  const seg=obj.segment;
  equal(intersect(plain,0,0,1,seg).t,98);
  equal(intersect({...plain,x:13},0,0,1,seg).t,100-Math.sqrt(3));
  equal(intersect({...plain,y:1},0,0,1,seg).mu,Math.sqrt(.75));
  equal(intersect({...plain,x:17,s:100},-1,0,0,seg).t,3);
  assert.equal(intersect({...plain,x:15},0,0,1,seg),null);
  assert.equal(intersect(plain,0,0,-1,seg),null);
  equal(gap([20,0,100],seg),6);
  assert.equal(assignWire([20,0,100],[obj]),'target');
  assert.equal(assignWire([20.01,0,100],[obj]),null);
  assert.throws(()=>capsule([1,1,1],[1,1,1],1,.1));
  const b={x:0,y:0,s:120,w:100,h:100,d:3,rho:.8};
  const near=capsule([-10,0,2],[10,0,2],1,.5);
  const blocked=createOptical({sub:32},[near,b])(plain,0);
  assert.equal(blocked.depth[27],0);
  assert.ok(createOptical({sub:32},[b])(plain,0).depth[27]>0);
});

test('wire family has analytic contact without using its enclosing box for scoring',()=>{
  const wire=capsule([0,162.5,200],[24,186.5,200],.25,.05);
  const scene={group:'wire',positive:true,spec:{scene:[],motion:'straight',cfg:{height:176,speed:100}},wire};
  equal(course(scene).hit.t,1.8875);
  assert.equal(assignWire([21,164,200],[wire]),null);
  assert.throws(()=>course({...scene,positive:false}));
  assert.throws(()=>course({...scene,wire:capsule([0,162.5,200],[0,173,250],.25,.05)}));
});

test('zero clock and averaged duty constraints, real slot order and packet cadence',()=>{
  assert.throws(()=>validate({hz:15,exposure:16}));
  assert.throws(()=>validate({hz:6,exposure:41}));
  assert.throws(()=>validate({order:'oracle'}));
  assert.notDeepEqual(validate(opt).slots,validate(optics('far.bands')).slots);
  const frames=record.records[0].frames;
  for(let i=0;i<frames.length;i++){
    const {raw}=frames[i];equal(raw.t,i/10);
    assert.equal(raw.band.length,1104);assert.equal(raw.tile.length,1152);
  }
  const info=assistance({height:170,mode:'band'},model);
  assert.throws(()=>info(0,null,14));
  assert.throws(()=>info(0,{t:0,pitch:0,roll:0,yaw:0,depth:Array(64).fill(0),hit:true}));
});

test('same finite band as reference, motion alignment cannot see future frames',()=>{
  const frames=record.records[0].frames;
  const f=()=>bandReader(validate(opt)),g=()=>stripe(validate(opt));
  const run=(end)=>{
    const read=f(),extra=g();
    return frames.slice(0,end).map(({raw})=>{
      const {t,depth,tile,ambient,band:counts}=raw;
      const a=read({t,depth,counts,ambient});
      assert.deepEqual(a,raw.weak.window);
      return [a,extra({t,depth,tile,ambient})];
    });
  };
  assert.deepEqual(run(9),run().slice(0,9));
  const m=new Float32Array(64*120).fill(0);
  const right=band(m);
  m[7*120+24]=m[32*120+24]=m[8*120+14]=m[8*120+61]=40;
  assert.deepEqual(band(m),right);
  assert.equal(right.length,compactSize);
  assert.throws(()=>f()({t:0,depth:Array(64),counts:[],ambient:1}));
  const {raw}=frames[0],v=g();
  v(raw);assert.throws(()=>v(raw));
});

test('additive lane keeps the original measurement, timing, and warning intact',()=>{
  const cfg={height:176,speed:120,delay:33},base={left:.6,right:0};
  const extra=supplement(cfg,{zone:'centre',hz:10});
  const p={t:.05,x:0,duck:0,lean:0,s:0};
  const f={t:0,views:[{x:0,y:135,s:16,pitch:10,depth:Array(64).fill(0)}]};
  const list=positions(f,[27,115,70]);
  assert.equal(extra(p,f,base,list),base);
  const v=extra({...p,t:.067},null,{left:0,right:0});
  assert.equal(v.source,list[0].source);
  assert.equal(v.captured,0);
  assert.throws(()=>extra({...p,t:.1},f,base,list));
  assert.throws(()=>positions(f,[27,115,70,27,115,70]));
  assert.throws(()=>positions(f,[0,NaN,1]));
  assert.equal(extra({...p,t:.21},null,base),base);
});

test('provisional range requires a distinct packet or same-row support',()=>{
  const check=uncertain(validate(opt)),d=new Float32Array(64);
  const f=t=>({t,depth:d,candidates:[7,100,2,8,100,2,10,110,1,11,110,1]});
  const a=check(f(0));
  assert.deepEqual(a.paired,[10,110,1,11,110,1]);assert.deepEqual(a.witness,[]);
  assert.throws(()=>check(f(0)));
  assert.deepEqual(check({t:.10,depth:d,candidates:[7,88,2]}).witness,[7,88,1]);
});

test('redirected rows are unavailable for hazards and only two rows may estimate head offset',()=>{
  const plan=foldGeometry(6),d=[.3,-.2,1];
  plan.reflect(plan.reflect(d)).forEach((v,k)=>equal(v,d[k]));
  const packet={depth:new Float32Array(64).fill(100),signal:new Float32Array(64).fill(21)};
  assert.equal(chooseDepth(packet,'mask').depth.filter(x=>x).length,48);
  const a=folded(course(pilot.scenes[0]),pilot.unit,opt,record.records[0]);
  assert.equal(a[0].depth.length,16);
  const tick=foldReader(opt);
  assert.throws(()=>tick(0,a[0]));
  assert.throws(()=>tick(.05,{...a[0],depth:packet.depth}));
  const obs=foldReader(opt);
  assert.ok(Math.abs(obs(.05,a[0]).cm)<2);
  assert.deepEqual(obs(.22),{ok:false,cm:0});
});

test('online consumer and offline judge agree at every tick with and without a measured head shift',()=>{
  for(const i of [0,1])for(const cue of [false,true])
    assert.ok(parity(record,i,opt,model,cue).checks>150);
});
