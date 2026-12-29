import {test} from 'node:test';
import assert from 'node:assert/strict';
import {episode,witness} from './onset.mjs';

// Synthetic decisions and point coordinates only. No optical rendering.
function ticks(fn){
  return Array.from({length:120},(_,i)=>{
    const id=fn(i);
    return {t:i/60,risk:id ? .45 : 0,id,kind:'primary'};
  });
}

test('a later timely run cannot repair a short first request',()=>{
  for(const interruption of [null,'background']){
    const v=ticks(i=>i<6||i>=12&&i<30?'target':interruption);
    const x=episode(v,2,true);
    assert.equal(x.correctFirst,true);
    assert.equal(x.initial,.1);
    assert.equal(x.held,.3);
    assert.equal(x.firstAndAnyHeld,true);
    assert.equal(x.strictFirst,false);
    assert.equal(x.bursts,interruption?1:2);
  }
  const wrong=ticks(i=>i===0?'other':'target');
  assert.equal(episode(wrong,2,true).anyHeld,true);
  assert.equal(episode(wrong,2,true).strictFirst,false);
});

test('start at the deadline and hold exactly 12 ticks, clipping at contact',()=>{
  const v=ticks(i=>i>=72&&i<84?'target':null);
  const x=episode(v,2,true);
  assert.equal(x.strictFirst,true);
  v[72].risk=.44999;
  assert.equal(episode(v,2,true).timely,false);
  v[72].risk=.45;
  v[83].risk=0;
  assert.equal(episode(v,2,true).strictFirst,false);
  const end=episode([{t:.99,id:'target',risk:.8}],1,true);
  assert.ok(Math.abs(end.initial-.01)<1e-8);
  assert.equal(end.anyHeld,false);
});

test('suppress only interpolation ticks, without re-ranking or changing the clock',()=>{
  const v=ticks(i=>i>=68&&i<90?'target':null);
  for(let i=68;i<74;i++)v[i].kind='interpolated';
  v[74].kind='weak';
  assert.equal(episode(v,2,true).strictFirst,true);
  const direct=episode(v,2,true,true);
  assert.equal(direct.first,74/60);
  assert.equal(direct.timely,false);
  const negative=episode(v,2,false,true);
  assert.equal(negative.first,74/60);
  assert.equal(negative.related,null);
  assert.equal(negative.held,0);
});

function proof(entries,q,added=false,weak=[],t=.2,captured=.1,arrival=8/60){
  const grid=p=>Object.assign(Array(64),Object.fromEntries(p));
  const frames=new Map([[.1,{arrival,main:grid(entries),weak:grid(weak)}]]);
  return witness({t,captured,source:q},frames,added);
}
test('a request must use its own channel, frame and already delivered sample',()=>{
  const a=[1,2,100],b=[2,3,80],main=[[2,a]],weak=[[8,b]];
  assert.deepEqual(proof(main,a),{kind:'primary',zones:[2]});
  assert.deepEqual(proof(main,b,true,weak),{kind:'weak',zones:[8]});
  assert.throws(()=>proof(main,b,false,weak),/No measured/);
  assert.throws(()=>proof(main,a,true,weak),/No measured/);
  assert.throws(()=>proof(main,a,false,weak,.12),/Undelivered/);
  assert.throws(()=>proof(main,a,false,weak,.2,0),/Undelivered/);
  assert.throws(()=>proof(main,a,false,weak,.2,.1,.11),/Undelivered/);
});

test('only adjacent in-band main points on the complete 3D segment provide support',()=>{
  const a=[0,0,100],b=[0,8,108],m=[0,2,102];
  const pair=[[9,a],[17,b]];
  assert.deepEqual(proof(pair,m),{kind:'interpolated',zones:[9,17],fraction:.25});
  assert.throws(()=>proof(pair,[0,2,103]),/No measured/);
  assert.throws(()=>proof(pair,[0,12,112]),/No measured/);
  assert.throws(()=>proof([[7,a],[8,b]],m),/No measured/);
  assert.throws(()=>proof([[9,a],[18,b]],m),/No measured/);
  assert.throws(()=>proof([[9,a],[10,[0,8,110]]],[0,4,105]),/No measured/);
  assert.throws(()=>proof([],m,true,pair),/No measured/);
});
