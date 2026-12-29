import {test} from 'node:test';
import assert from 'node:assert/strict';
import {createToF} from '../tof.mjs';
import {basis,createOptical,project} from './optical.mjs';

const cfg={res:8,fov:45,seed:33,ambient:12,power:100,noise:false,exposure:15};
const camera={t:.25,x:0,y:0,s:0,pitch:0,roll:0,yaw:0};
const panel=(cm,rho=.5)=>({x:0,y:0,s:cm+1,w:500,h:500,d:2,rho});
const side=(cm,rho=.5)=>({x:cm+Math.sign(cm),y:0,s:0,w:2,h:500,d:500,rho});
const setup=(boxes,options={})=>createOptical({...cfg,keepZones:true,...options},boxes);
const near=(x,y,eps=1e-12)=>assert.ok(Math.abs(x-y)<=eps,x+' != '+y);
const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0);
const subtract=(a,b)=>a.map((x,i)=>x-b[i]);

test('roll then pitch then yaw: signs and orthonormality in world coordinates',()=>{
  for(const [angles,index,axis] of [
    [{roll:90},0,[0,1,0]],[{pitch:90},2,[0,1,0]],[{yaw:90},2,[1,0,0]],
    [{roll:90,pitch:90,yaw:90},0,[-1,0,0]]
  ])basis(angles)[index].forEach((x,i)=>near(x,axis[i]));
  const axes=basis({roll:27,pitch:52,yaw:-17});
  for(let i=0;i<3;i++)for(let j=0;j<3;j++)near(dot(axes[i],axes[j]),i===j?1:0);
  assert.throws(()=>basis({roll:NaN}),RangeError);
});

test('fixed pitch, moving origin: exact v2 depth and 120-bin counts; Float32 reprojection',()=>{
  const rig=(_,c)=>[{...c,cols:8,rows:8,fov:45,vfov:45}];
  const objects=[{...panel(172,.18),w:63,h:4,x:-15,y:25},{...panel(118),x:9,w:7,h:91},
    {...panel(12,0),x:4,w:2,h:20},{...panel(240),x:-33,w:80,h:151}];
  for(const noise of [false,true])for(const pitch of [-6,0,6,12]){
    const c={...camera,pitch};
    const ref=createToF({...cfg,noise},objects,rig);
    const full=setup(objects,{noise}),fast=setup(objects,{noise,keepZones:false});
    for(const [i,samples] of [[2,[c,c,c]],[4,[{...c,x:-1,s:-2},{...c,x:.3,s:-1},c]]]){
      const original=ref(c,i,samples),raw=full(c,i,samples);
      const compact=fast(c,i,samples);
      assert.deepEqual(raw.zones,original.views[0].zones);
      assert.deepEqual(raw.depth,original.views[0].depth);
      assert.deepEqual(compact,{t:raw.t,depth:raw.depth});
      const {points}=project(compact,c);
      assert.ok(points.length>0);
      assert.equal(points.length,original.points.length);
      points.forEach((p,j)=>p.forEach((x,k)=>near(x,original.points[j][k],2e-5)));
    }
  }
});

test('three independent exposure orientations contribute three return times',()=>{
  const left={...camera,yaw:-90},right={...camera,yaw:90};
  const sensor=setup([side(-250),side(90),panel(170)]);
  const mixed=sensor(camera,1,[left,camera,right]);
  const stationary=sensor(camera,1);
  assert.deepEqual(stationary,sensor(camera,1,[camera,camera,camera]));
  for(const cm of [90,170,250]){
    const bin=Math.floor(cm/3.7474);
    assert.ok(mixed.zones[27].hist[bin]>40);
    if(cm!==170)assert.ok(stationary.zones[27].hist[bin]<13);
  }
  assert.ok(mixed.zones[27].hist[45]<stationary.zones[27].hist[45]);
  // Only exposure samples affect the photons; the end pose labels time.
  assert.deepEqual(mixed,sensor({...right,x:17},1,[left,camera,right]));
});

test('mixed roll, pitch, yaw at fixed origin: a single illuminated third gets 1/3 power',()=>{
  const small={...panel(130),w:14,h:12,x:0,y:34};
  const rolled={...camera,roll:90},up={...camera,pitch:70},back={...camera,yaw:179};
  const a=setup([small],{power:75})(camera,0,[up,rolled,back]);
  const b=setup([small],{power:25})(rolled,0);
  assert.deepEqual(a,b);
  assert.ok(a.depth.some(d=>d>0));
  assert.notDeepEqual(a.depth,setup([small],{power:25})(camera,0).depth);
});

test('rotated first-surface occlusion and slant gating are not an axial depth cutoff',()=>{
  const c={...camera,yaw:90,roll:45};
  const wall=setup([side(385)])(c,0);
  assert.equal(wall.zones[0].status,'outside');
  assert.equal(wall.depth[0],0);
  near(wall.depth[27],385,1.5);
  // A black blocker inside NEAR still occludes all farther returns.
  const blocked=setup([side(170),side(10,0)])(c,0);
  assert.deepEqual(blocked,setup([])(c,0));
  const close=setup([side(10),side(170)])(c,0);
  assert.equal(close.zones[27].status,'outside');
  assert.ok(close.depth.every(d=>d===0));
});

test('reprojection uses only measured axial depth and independent assumed extrinsics',()=>{
  const trueCamera={...camera,x:17,y:135,s:16,pitch:8,roll:-5,yaw:4};
  const observation=createOptical(cfg,[{...panel(205),y:135}])(trueCamera,5);
  assert.deepEqual(Object.keys(observation),['t','depth']);
  const blind={...observation,get zones(){throw Error('no access to diagnostic data')}};
  const a={...camera,t:888,x:3,y:4,s:5,pitch:12,yaw:30,roll:-9,hidden:'truth'};
  const frame=project(blind,a),other=project(blind,camera);
  assert.equal(frame.t,trueCamera.t);
  assert.equal(frame.points.length,64);
  assert.notDeepEqual(other.points,frame.points);
  const [view]=frame.views;
  assert.ok(!('hidden' in view)&&!('zones' in view)&&!('t' in view));
  const [R,U,F]=basis(a),r=subtract(frame.points[0],[a.x,a.y,a.s]);
  near(dot(r,F),observation.depth[0]);
  near(dot(r,R),-observation.depth[0]*.875*Math.tan(Math.PI/8));
  near(dot(r,U),observation.depth[0]*.875*Math.tan(Math.PI/8));
  view.depth.fill(0);
  assert.deepEqual(other,project(blind,camera));
});

test('seeded replays isolate cached darkness and preserve diagnostic snapshots',()=>{
  const subject=setup([panel(175)],{noise:true});
  const first=subject(camera,3),snapshot=structuredClone(first);
  subject({...camera,yaw:180},3);
  assert.deepEqual(first,snapshot);
  const compact=setup([],{noise:true,keepZones:false});
  const dark=compact(camera,3);
  dark.depth.fill(77);
  assert.deepEqual(compact(camera,3).depth,setup([],{noise:true})(camera,3).depth);
  assert.deepEqual(first,subject(camera,3));
  assert.notDeepEqual(first.zones[27].hist,subject(camera,4).zones[27].hist);
  assert.throws(()=>setup([],{res:4}),RangeError);
  assert.throws(()=>setup([],{exposure:0}),RangeError);
  assert.throws(()=>compact({...camera,x:NaN},1),RangeError);
});

test('quality is opt-in and shares exactly the same returns; invalid zones stay zero',()=>{
  const boxes=[{...panel(155),w:77,h:38},{...panel(12),w:3,h:4,x:-3}];
  for(const noise of [false,true]){
    const c={...cfg,noise},sensor=createOptical({...c,quality:true},boxes);
    const plain=createOptical(c,boxes)(camera,7);
    const diagnostic=setup(boxes,{noise,quality:true})(camera,7);
    const raw=sensor(camera,7);
    assert.deepEqual(Object.keys(raw),['t','depth','signal']);
    assert.deepEqual(raw.depth,plain.depth);
    assert.deepEqual(raw.signal,diagnostic.signal);
    assert.deepEqual(raw.signal,Float32Array.from(diagnostic.zones,z=>z.range?z.signal:0));
    assert.ok(raw.signal.some(x=>x>0)&&raw.signal.some(x=>x===0));
    assert.deepEqual(project(raw,camera),project(plain,camera));
    raw.signal.fill(-1);
    assert.deepEqual(sensor(camera,7).signal,diagnostic.signal);
    assert.ok(!('signal' in createOptical({...c,quality:1},boxes)(camera,7)));
  }
});
