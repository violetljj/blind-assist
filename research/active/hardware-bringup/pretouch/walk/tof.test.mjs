import {test} from 'node:test';
import assert from 'node:assert/strict';
import {rig} from './sense.mjs';
import {createToF} from './tof.mjs';

const cfg={res:8,fov:45,pitch:0,height:176,mount:'chest',noise:false,seed:17};
const start={t:0,x:0,s:0,lean:0,duck:0};
const panel=(cm,rho=.5)=>({x:0,y:135,s:cm+17,w:500,h:500,d:2,rho});
const sensor=(objects,c={})=>createToF({...cfg,...c},objects,rig);
const zone=(objects,c={})=>sensor(objects,c)(start,0).views[0].zones[27];
const near=(a,b,tol)=>assert.ok(Math.abs(a-b)<tol,a+' differs from '+b);

test('dToF: round trip, slant vs axial depth, reprojection, off-axis falloff',()=>{
  const f=sensor([panel(200)])(start,0),v=f.views[0];
  assert.equal(f.points.length,64);
  const centre=v.zones[27],corner=v.zones[0];
  near(centre.range,200,1);
  near((centre.peak+.5)*centre.binNs,4/299792458*1e9,.2);
  assert.ok(corner.range>centre.range+18);
  assert.ok(corner.signal<centre.signal);
  near(v.depth[0],200,1);
  near(f.points[0][2]-v.s,v.depth[0],1e-4);
  near(Math.hypot(...f.points[0].map((p,i)=>p-[v.x,v.y,v.s][i])),corner.range,1e-6);
  assert.throws(()=>sensor([],{res:24}),/8×8/);
});

test('dToF: diffuse link budget, inverse square and longer integration',()=>{
  const ref=zone([panel(150)]);
  const far=zone([panel(300)]),half=zone([panel(150,.25)]);
  // Small deviations from 4 and 2 are expected from the finite extraction
  // window, finite FoV and first-photon pile-up.
  near(ref.signal/far.signal,4,.08);near(ref.signal/half.signal,2,.03);
  const doubled=zone([panel(150)],{exposure:30});
  near(doubled.signal/ref.signal,2,.001);
  near(doubled.snr/ref.snr,Math.SQRT2,.001);
  assert.ok(zone([panel(100)],{power:200}).signal<zone([panel(100)]).signal*2);
});

test('dToF: one zone mixes two echoes and can favour a brighter distant object',()=>{
  const front={...panel(100),x:-70,w:130};
  const a=zone([front,panel(200)]),b=zone([{...front,rho:.01},panel(200)]);
  assert.ok(a.hist[26]>100&&a.hist[53]>100);
  near(a.range,100,1);near(b.range,200,1);
  assert.deepEqual(zone([panel(200),front]),a);
  // A full opaque near target cannot be seen through, even in a blind zone.
  const blocked=zone([panel(200),panel(10)]);
  assert.equal(blocked.range,0);assert.equal(blocked.status,'outside');
  assert.ok(blocked.hist[53]<blocked.ambient);
  assert.equal(zone([panel(410)]).status,'outside');
});

test('dToF: background suppression, weak status, no magic depth for empty space',()=>{
  const target=[panel(200)];
  const dim=zone(target,{power:10,ambient:0}),bright=zone(target,{power:10,ambient:100});
  assert.equal(dim.status,'ok');assert.equal(bright.status,'weak');
  assert.equal(bright.range,0);assert.ok(bright.snr<dim.snr);
  assert.equal(zone(target,{power:10,ambient:100,exposure:40}).status,'ok');
  const empty=sensor([])(start,0);
  assert.equal(empty.points.length,0);
  assert.ok(empty.views[0].zones.every(z=>!z.range&&z.status==='weak'&&z.hist[0]>0));
});

test('dToF: shot noise reproducible per camera, zone and frame; variance scales with mean',()=>{
  const streams=sensor([],{noise:true,mount:'dual'});
  const a=streams(start,0),b=streams(start,1);
  assert.deepEqual(a,streams(start,0));
  const z=frame=>frame.views[0].zones[5];
  assert.notDeepEqual(z(a).hist,z(b).hist);
  assert.notDeepEqual(z(a).hist,a.views[1].zones[5].hist);
  const sample=Array.from({length:64},(_,i)=>z(streams(start,i)).hist.slice(0,16));
  const values=sample.flatMap(v=>Array.from(v)),n=values.length;
  const mean=values.reduce((sum,v)=>sum+v,0)/n;
  const variance=values.reduce((sum,v)=>sum+(v-mean)**2,0)/n;
  assert.ok(values.every(Number.isInteger));
  near(mean,12.1,1);near(variance,mean,2);
});

test('dToF: stationary sub-exposures agree and motion integrates different returns',()=>{
  const sample=sensor([panel(200)]);
  const end={...start,t:.1,s:4};
  assert.deepEqual(sample(end,5,[end,end,end]),sample(end,5));
  const exposure=sample(end,5,[start,{...start,s:2},end]);
  const mixed=exposure.views[0].zones[27];
  near(mixed.range,198.6,.5);
  near(exposure.points[27][2],218,.5); // estimated from end pose, not world truth
  const shifted=sample(end,5).views[0].zones[27];
  assert.ok(shifted.range<mixed.range);
  assert.ok(mixed.signal<shifted.signal);
});
