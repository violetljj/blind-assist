import {test} from 'node:test';
import assert from 'node:assert/strict';
import {neckRig} from './neck-rig.mjs';
import {neck,neckDelta,neckFused,neckTrace,neckReader,biasFit} from './neck.mjs';
import {inertialTrack,sampleIMU} from '../sweep/imu.mjs';
import {bodySpecific} from '../sweep/body-imu.mjs';
import {gait} from './gait.mjs';
import {routes} from './neck-bench.mjs';

const ideal={name:'ideal',unit:{kind:'static'}},rad=Math.PI/180;
const near=(x,y,e=1e-7)=>assert.ok(Math.abs(x-y)<e,x+' vs '+y);
const profile={name:'normal',unit:{kind:'rough',wearSeed:1379,offset:1.1}};
function track(patch){
  return Array.from({length:181},(_,i)=>{
    const t=i/60,u=Math.max(0,Math.min(1,(t-.30)/.5));
    return {t,x:0,duck:0,lean:0,roll:0,pitch:0,yaw:0,...patch(u,t)};
  });
}

test('pure yaw translates the forehead IMU but leaves the stationary centre unchanged',()=>{
  const p=track(u=>({yaw:25*u}));
  const out=neckTrace(p,7,ideal);
  near(out.raw.at(-1),10*Math.sin(25*rad));
  for(const name of ['angle','delta','open','fused'])
    for(const x of out[name])near(x,0);
});

test('roll alone can suggest the wrong side, duration and lever length matter',()=>{
  const p=track(u=>({roll:15*u,lean:6*u,yaw:-20*u}));
  const o=neckTrace(p,82,ideal);
  near(o.angle.at(-1),-22*Math.sin(15*rad));
  near(o.open.at(-1),6);
  // 12 cm/s slide lasting .5 s, deliberately below the fast motion trigger.
  assert.equal(o.delta.at(-1),0);
  for(const length of [17,26]){
    const hinge=track(u=>({roll:-Math.asin(7*u/length)/rad,lean:7*u}));
    near(neck(hinge,56,ideal).at(-1),7*22/length);
  }
});

test('opposite absolute head offsets can generate identical noisy six-axis streams',()=>{
  const a=track(u=>({lean:-6,pitch:6*u,yaw:-25*u}));
  const b=a.map(p=>({...p,lean:6}));
  const left=neckRig(a,141,profile),right=neckRig(b,141,profile);
  for(let k=-100;k<=300;k++)for(const key of ['head','chest'])
    assert.deepEqual(left[key](k),right[key](k));
  assert.deepEqual(neckTrace(a,141,profile),neckTrace(b,141,profile));
});

test('same torso samples as the active-motion chest replay, even during head motion',()=>{
  const {kind,wearSeed,offset}=profile.unit;
  const p=track(u=>({x:17*u,duck:9*u,lean:7*u,roll:-12*u,yaw:-19*u}));
  const rig=neckRig(p,141,profile);
  const reference=sampleIMU(bodySpecific(p,inertialTrack(kind,wearSeed,offset)),wearSeed);
  for(let k=-100;k<=300;k++)assert.deepEqual(rig.chest(k),reference(k));
});

test('prefix, delayed packets, repeated calls, missing warm-up and bad clocks',()=>{
  const r=routes(10,7917),p=gait(r.poses,r.key,'mixed');
  const out=neckTrace(p,66,profile);
  for(const i of [0,3,13,30,73,121,150,202]){
    const q=neckTrace(p.slice(0,i+1),66,profile);
    for(const k of Object.keys(q))assert.deepEqual(q[k],out[k].slice(0,i+1));
  }
  const reader=neckReader(neckRig(p,66,profile),profile.name);
  assert.equal(reader(.05).index,-1);
  assert.equal(reader(4/60).index,2);
  assert.equal(reader(2).fused,out.fused[120]);
  assert.deepEqual(reader(2),reader(2));
  assert.throws(()=>reader(.5));
  assert.throws(()=>neckReader({head:()=>[0,0,0,0,0,0]}));
  assert.throws(()=>neck([],42));
  assert.throws(()=>neck(p,42,{name:'unknown'}));
  assert.throws(()=>neck([...p,p.at(-1)],42));
});

test('gravity sphere fit tolerates imprecise faces and rejects repeated poses',()=>{
  const v=[.005,-.01,.002],faces=[[1,.05,.20],[1,.1,.1],[-1,.1,.1],
    [.1,1,.1],[0,-1,0],[0,0,-1],[0,0,1]];
  const points=faces.map(m=>m.map((x,i)=>x/Math.hypot(...m)+v[i]));
  const fit=biasFit(points);
  for(let i=0;i<3;i++)near(fit[i],v[i]);
  assert.equal(biasFit(Array(6).fill(points[0])),null);
  assert.throws(()=>neckReader({means:[]},'normal',true));
});

test('fast translation excites a signed difference peak despite zero head roll',()=>{
  for(const sign of [-1,1]){
    const p=track((u,t)=>({lean:sign*Math.max(0,Math.min(8,(t-.3)*45))}));
    const d=neckDelta(p,6,ideal);
    assert.ok(d[20]===0&&d[60]*sign>4&&d[60]*sign<=13);
    assert.deepEqual(neckFused(p,6,ideal),d);
    assert.ok(neck(p,6,ideal).every(v=>v===0));
  }
});
