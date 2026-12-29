import test from 'node:test';
import assert from 'node:assert/strict';
import {createToF} from '../tof.mjs';
import {rig} from '../sense.mjs';
import {createArray} from './array.mjs';

const cfg={height:176,mount:'chest',res:8,fov:45,pitch:0,noise:false,seed:17,
  ambient:12,exposure:15,power:100};
const pose={t:1,s:0,x:0,lean:0,duck:0};
const wall=(cm,rho=.5)=>({x:0,y:135,s:cm+17,w:500,h:500,d:2,rho});
const view=(res,objects,mode='fixed',lattice=32,options={})=>
  createArray({...cfg,res,...options},objects,rig,mode,lattice)(pose,0).views[0];

test('8×8 / 32: both physical modes reproduce the frozen sensor, including raw counts',()=>{
  const exposure=[{...pose,x:2,s:-2},{...pose,x:1,s:-1},pose];
  const objects=[{...wall(83),w:41,h:12,x:19},{...wall(185,.18),w:58,h:4,y:151}];
  for(const noise of [false,true])for(const mount of ['chest','dual']){
    const c={...cfg,noise,mount,pitch:mount==='dual'?-6:12};
    const reference=createToF(c,objects,rig);
    const channels=['fixed','equal'].map(m=>createArray(c,objects,rig,m));
    for(const [i,samples] of [[0,exposure],[2,[pose]]]){
      const frame=reference(pose,i,samples);
      assert.ok(frame.points.length>0);
      for(const run of channels)assert.deepEqual(run(pose,i,samples),frame);
    }
  }
});

test('fixed keeps total resources; equal buys a constant nominal per-zone budget',()=>{
  for(const res of [4,8,16]){
    const area=64/(res*res);
    const a=view(res,[wall(180)]),b=view(res,[wall(180)],'equal');
    assert.deepEqual([a.cols,a.rows,a.fov,a.vfov],[res,res,45,45]);
    assert.equal(a.zones.length,res*res);
    for(let i=0;i<a.zones.length;i++){
      const x=a.zones[i],y=b.zones[i];
      assert.equal(x.ambient,(cfg.ambient+.1)*area);
      assert.equal(y.ambient,cfg.ambient+.1);
      // Scaling signal, background AND opportunity count together preserves
      // the per-channel first-hit probabilities at every time bin.
      assert.deepEqual(x.hist,y.hist.map(v=>v*area));
    }
  }
});

test('fixed re-bins a common field of rays with no gain in total optical budget',()=>{
  const total=v=>v.zones.reduce((s,z)=>s+z.hist.reduce((a,b)=>a+b,0),0);
  const objects=[{...wall(225),h:6,y:154,w:60,x:-14},wall(270,.04)];
  for(const lattice of [32,64]){
    const counts=(res,boxes)=>total(view(res,boxes,'fixed',lattice,{ambient:0,power:10}));
    const net=[4,8,16].map(res=>counts(res,objects)-counts(res,[]));
    assert.ok(net.every(x=>x>0&&Math.abs(x/net[1]-1)<.001)); // small first-hit losses
  }
});

test('ideal uses only the first visible centre-ray hit and gates slant range',()=>{
  for(const res of [4,8,16]){
    const near=view(res,[wall(12,0),wall(120)],'ideal');
    assert.ok(near.depth.every(d=>d===0));
    const black=view(res,[wall(200,0)],'ideal',64,{noise:true,power:0});
    assert.equal(black.depth.length,res*res);
    assert.ok(black.depth.every(d=>d===200));
    const far=view(res,[wall(385)],'ideal');
    assert.ok(far.depth.some(d=>d===0)&&far.depth.some(d=>d===385));
  }
});

test('a thin bar can fall exactly between zone centres',()=>{
  const bar={...wall(200),h:1,y:135+200*Math.tan(Math.PI/8)/16};
  const hits=[4,8,16].map(n=>view(n,[bar],'ideal').depth.filter(d=>d>0).length);
  assert.deepEqual(hits,[0,0,16]);
});

test('64² sensitivity pass can reveal a sub-ray gap in the default 32² integration',()=>{
  const bar={...wall(200),h:1,y:135+200*Math.tan(Math.PI/8)/64};
  for(const res of [4,8,16]){
    const lit=lattice=>view(res,[bar],'fixed',lattice).zones.some(z=>z.signal>1);
    assert.equal(lit(32),false);
    assert.equal(lit(64),true);
  }
});

test('noisy dark-frame cache does not leak between resolutions, cameras or replays',()=>{
  const read=res=>createArray({...cfg,res,noise:true,mount:'dual'},[],rig,'equal')(pose,3);
  const expected=read(16),edited=read(16);
  edited.views[0].zones[0].hist.fill(-1);
  assert.notDeepEqual(expected.views[0].zones[0].hist,expected.views[1].zones[0].hist);
  for(const res of [4,8])assert.equal(read(res).views[1].zones.length,res*res);
  assert.deepEqual(read(16),expected);
});

test('invalid grids and budgets are rejected',()=>{
  assert.throws(()=>view(12,[]),RangeError);
  assert.throws(()=>view(8,[],'unknown'),RangeError);
  assert.throws(()=>view(8,[],'fixed',16),RangeError);
});
