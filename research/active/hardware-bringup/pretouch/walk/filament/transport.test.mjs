import {test} from 'node:test';
import assert from 'node:assert/strict';
import {compactSize,bandReader} from './weak.mjs';
import {compactReader,costs,layouts,region} from './transport.mjs';
import {validate} from './shoot.mjs';
import {optics} from './profiles.mjs';
import {random} from './gait.mjs';
const profile=validate(optics('far.arc.tile'));

test('subset packet size includes separately word-aligned data blocks',()=>{
  assert.deepEqual(Object.values(layouts).map(s=>costs(s).bytes),[5668,3000,2008,2008]);
  assert.equal(costs({width:8,height:8,bins:16}).bytes,5468);
  for(const layout of Object.values(layouts)){
    const take=region(layout),v=take(new Float32Array(compactSize));
    assert.equal(v.length,layout.width*layout.height*layout.bins);
    assert.throws(()=>take(new Float32Array(22)));
    assert.throws(()=>compactReader(profile,layout)({t:0,counts:v.slice(1)}));
  }
  assert.throws(()=>region({...layouts.trim,y:2}));
});
test('changing omitted cells, rows or time bins cannot reach a small reader',()=>{
  const zero=new Float32Array(compactSize),changed=zero.slice();
  for(let z=0;z<24;z++)for(let i=0;i<46;i++)
    if(z%8<2||z%8>5||i<1||i>=33)changed[z*46+i]=150;
  const take=region(layouts.mini);
  assert.deepEqual(take(zero),take(changed));
  changed[2*46+1]=69;
  assert.equal(take(changed)[0],69);
});
test('full crop agrees with existing bounded readout including causal history',()=>{
  const rng=random(71277),read=bandReader(profile),other=compactReader(profile,layouts.wide);
  const take=region(layouts.wide),depth=new Float32Array(64);
  for(let i=0;i<20;i++){
    const counts=Float32Array.from({length:compactSize},()=>Math.floor(rng()*9));
    const input={t:i/10,depth,counts,ambient:2.5};
    assert.deepEqual(read(input),other({...input,counts:take(counts)}));
  }
});
