import {test} from 'node:test';
import assert from 'node:assert/strict';
import {combine,packetSize,groupedReader} from './grouped.mjs';
import {sumEight} from './coarse.mjs';
import {compactSize} from './weak.mjs';
const depth=new Float64Array(64);

test('aggregation preserves the aperture and loses sub-cell detail',()=>{
  const a=Float32Array.from({length:compactSize},(_,i)=>i);
  assert.deepEqual(sumEight(a),combine(a,8));
  assert.throws(()=>packetSize(0));assert.throws(()=>packetSize(5));
  for(const m of [1,2,4,8]){
    const b=a.slice();
    for(let h=0;h<24;h++){
      b[h*46]=0;b[h*46+44]=123;
      for(let k=0;k<40;k+=m){
        const i=h*46+k+1,j=i+m-1;
        [b[i],b[j]]=[b[j],b[i]];
      }
    }
    assert.equal(combine(a,m).length,packetSize(m));
    assert.deepEqual(combine(a,m),combine(b,m));
  }
});

test('causal peak estimates require a contiguous row and separated main return',()=>{
  const get=(m,indices,current=depth)=>{
    const a=new Float32Array(compactSize).fill(2);
    for(const i of indices)for(let j=-6;j<=6;j++)a[46*i+17+j]+=Math.round(100*Math.exp(-.5*(j/1.5)**2));
    const read=groupedReader({},m),packet={t:.1,bins:combine(a,m),background:m*2,depth:current};
    assert.throws(()=>read({...packet,bins:[0]}));
    const result=read(packet);
    assert.throws(()=>read(packet));
    return result;
  };
  for(const m of [1,2,4,8]){
    assert.deepEqual(get(m,[]),[]);assert.deepEqual(get(m,[2]),[]);
    assert.deepEqual(get(m,[7,8]),[]);
    assert.deepEqual(get(m,[3,4],depth.map(()=>153)),[]);
    const result=get(m,[3,4]);
    assert.equal(result.length,6);
    assert.equal(result[0],11);assert.equal(result[3],12);
    assert.ok(Math.abs(result[1]-120)<5);
  }
});
