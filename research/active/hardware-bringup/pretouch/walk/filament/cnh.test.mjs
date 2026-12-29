import test from 'node:test';
import assert from 'node:assert/strict';
import {stress,toStripe} from './cnh.mjs';
import {stripe} from './stripe.mjs';
import {tiles} from './crop.mjs';

const n=tiles.cols*tiles.rows;
const packet=()=>({
  t:.1,ambient:9.5,
  tile:Uint16Array.from({length:n*tiles.bins},(_,i)=>i%19),
  depth:Float32Array.from({length:64},(_,i)=>i+50)
});

test('signed compact residuals keep negative fluctuations until the common pedestal is restored',()=>{
  const {t,depth}=packet(),levels=new Float64Array(n).fill(0);
  levels.fill(12,n/2);
  const net=new Float64Array(n*tiles.bins);
  net.set([-12,-3,0,3]);
  const a=toStripe({net,levels,t,depth},.5);
  assert.equal(a.ambient,3);
  assert.deepEqual(Array.from(a.tile.slice(0,4)),[0,1.5,3,4.5]);
  assert.equal(a.depth,depth);
  assert.equal(net[0],-12);
});

test('inverse mapping under ideal uniform background leaves the full 24 by 48 input unchanged',()=>{
  const p=packet(),gain=2.5;
  const net=Float64Array.from(p.tile,a=>(a-p.ambient)*gain);
  const levels=new Float64Array(n).fill(p.ambient*gain);
  const adapted=toStripe({...p,net,levels},1/gain);
  assert.deepEqual(adapted.tile,Float32Array.from(p.tile));
  assert.equal(adapted.ambient,p.ambient);
  assert.deepEqual(stripe({exposure:22})(adapted),stripe({exposure:22})(p));
});

test('same seed and time yield paired, deterministic instrument errors without pose, labels or mutation',()=>{
  const a=packet(),frozen=structuredClone(a);
  for(const kind of ['mild','harsh']){
    const opt={kind,seed:-915027},r=stress(a,opt);
    const b=structuredClone(a);
    b.tile[8]+=20;
    const w=stress({...b,group:'rod',poses:[],truth:3},opt);
    assert.equal(r.ambient,w.ambient);
    assert.ok(w.tile[8]>r.tile[8]);
    w.tile[8]=r.tile[8];
    assert.deepEqual(w,r);
    assert.deepEqual(r,stress(a,opt));
    assert.ok(r.tile.every(v=>v>=0&&Number.isFinite(v)));
    assert.notDeepEqual(r,stress({...a,t:.2},opt));
    assert.notDeepEqual(r,stress(a,{...opt,seed:12}));
    assert.equal(r.depth,a.depth);
    assert.equal(r.t,a.t);
  }
  assert.deepEqual(a,frozen);
});

test('invalid widths, seeds and calibration units cannot masquerade as valid compact data',()=>{
  const p=packet(),opt={kind:'harsh',seed:1};
  const blank={...p,tile:new Uint16Array(p.tile.length),ambient:0};
  assert.ok(stress(blank,opt).tile.every(v=>v===0));
  assert.throws(()=>stress({...p,tile:[0]},opt));
  assert.throws(()=>stress({...p,ambient:NaN},opt));
  assert.throws(()=>stress(p,{...opt,kind:'default'}));
  assert.throws(()=>stress(p,{...opt,seed:undefined}));
  const valid={...p,net:p.tile,levels:new Float64Array(n)};
  assert.throws(()=>toStripe(valid,0));
  assert.throws(()=>toStripe({...valid,levels:[0]}));
  valid.levels[0]=NaN;
  assert.throws(()=>toStripe(valid));
});
