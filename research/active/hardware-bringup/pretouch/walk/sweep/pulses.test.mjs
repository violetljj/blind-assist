import {test} from 'node:test';
import assert from 'node:assert/strict';
import {pulser} from './pulses.mjs';

const v=d=>({left:1,right:0,captured:0,source:[0,0,d]});
const off={left:0,right:0,source:null};
function run(style,path){
  const f=pulser(style),events=[];
  for(let k=0;k<path.length;k++){
    const a=path[k]?v(path[k]):off;
    const b=f(k/60,a);
    if(b.source){
      assert.equal(a,b);
      events.push(k);
    }
  }
  return events;
}

test('first activation is immediate and each style keeps the minimum interval',()=>{
  const points=Array(60).fill(110);
  assert.deepEqual(run('tracked',points),[0,24,48]);
  assert.deepEqual(run('periodic',points),[0,24,48]);
  assert.deepEqual(run('rising',points),[0]);
  assert.deepEqual(run('rising',[100,0,110,110,110,110,110,110]),[0,7]);
});

test('switching to a rear surface does not require a silent tick in tracked mode',()=>{
  const points=Array(10).fill(100).concat(Array(8).fill(165),Array(5).fill(102));
  assert.deepEqual(run('tracked',points),[0,10]);
  assert.deepEqual(run('rising',points),[0]);
  assert.deepEqual(run('periodic',points),[0]);
  assert.deepEqual(run('tracked',[100,190,0,0,0,0,0,0]),[0]);
});

test('invalid inputs cannot trigger a pulse',()=>{
  assert.throws(()=>pulser('bad'));
  assert.throws(()=>pulser()(0,{left:1,right:0}));
  const f=pulser();
  f(.1,off);
  assert.throws(()=>f(.1,off));
});

test('one additional repeat is bounded and separated from the first',()=>{
  const path=Array(40).fill(120);
  assert.deepEqual(run('renew',path),[0,7,31,38]);
  assert.deepEqual(run('change',path),[0,24]);
});
