import {test} from 'node:test';
import assert from 'node:assert/strict';
import {coarseReader,sumEight} from './coarse.mjs';
import {compactSize} from './weak.mjs';

const depth=new Float32Array(64);
const example=(where=[3,4])=>{
  const bins=new Float64Array(120).fill(3);
  for(const z of where)bins.set([3,3,151,57,3],5*z);
  return {depth,bins,background:3};
};

test('exactly five 8-cell groups per zone, no access to fine partition or omitted bins',()=>{
  const a=new Float32Array(compactSize),b=a.slice();
  for(let z=0;z<24;z++){
    a[46*z]=200;
    for(let j=41;j<46;j++)b[46*z+j]=99;
    for(let j=0;j<5;j++){
      a[46*z+j*8+1]=j+z;
      b[46*z+j*8+8]=j+z;
    }
  }
  const out=sumEight(a);
  assert.equal(out.length,120);
  assert.deepEqual(out,sumEight(b));
  for(let i=0;i<120;i++)assert.equal(out[i],Math.floor(i/5)+i%5);
  assert.throws(()=>sumEight(a.slice(1)));
});

test('row break, blank, isolated evidence and an existing nearby range suppress coarse lobes',()=>{
  const take=coarseReader({});
  for(const list of [[],[2],[7,8],[14,17]]){
    assert.deepEqual(take(example(list)),{mid:[],fit:[]});
  }
  assert.deepEqual(take({...example(),depth:depth.map(()=>170)}),{mid:[],fit:[]});
  assert.throws(()=>take({...example(),bins:[...depth]}));
  assert.throws(()=>take({...example(),bins:example().bins.fill(-1)}));
  assert.throws(()=>take({...example(),background:-1}));
  assert.throws(()=>coarseReader({},-2));
});

test('peak with a distinct right wing shifts away from midpoint, without fabricating new bins',()=>{
  const take=coarseReader({}),{mid,fit}=take(example());
  assert.equal(mid.length,6);
  assert.equal(fit.length,6);
  assert.equal(fit[0],11);assert.equal(fit[3],12);
  assert.ok(fit[1]>mid[1]+3&&fit[1]<mid[1]+15);
  const packet=example();
  for(const z of [3,4])packet.bins.set([3,57,151,3,3],5*z);
  const left=take(packet);
  assert.deepEqual(left.mid,mid);
  assert.ok(left.fit[1]<mid[1]-3);
});
