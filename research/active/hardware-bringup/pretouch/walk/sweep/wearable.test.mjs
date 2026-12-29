import {test} from 'node:test';
import assert from 'node:assert/strict';
import {receiver,wearable} from './wearable.mjs';
import {session} from './feed.mjs';
import {minimal} from './feed-check.mjs';
import {capture} from './stream.mjs';
import {profiles} from './acquisition.mjs';

const config={height:176};
function packet(t,d=120){
  return {t,depth:Array(64).fill(d),pitch:6,roll:0,yaw:0};
}

test('only known calibration and complete delivered packets reach the consumer',()=>{
  assert.throws(()=>receiver({...config,speed:141}),/configuration/);
  const feed=receiver(config),z=packet(0);
  assert.throws(()=>feed.tick(.1),/Clock/);
  assert.equal(feed.tick(0).health,'starting');
  assert.throws(()=>feed.tick(1/60,z),/Undelivered/);
  for(const f of [{...z,hit:true},{...z,pitch:NaN},{...z,depth:[1]},{...z,depth:Array(64).fill(-2)}])
    assert.throws(()=>feed.tick(2/60,f));
  const q=feed.tick(2/60,z);
  z.depth[0]=0;
  assert.equal(q.f.views[0].depth[0],120);
  assert.equal(q.p.lean,0);
  assert.equal(q.p.rate,130);
  assert.throws(()=>feed.tick(.05,z),/repeated/);
  assert.equal(feed.tick(.05).health,'receiving');
  assert.equal(feed.tick(.10,packet(4/60,0)).health,'empty');
  assert.throws(()=>feed.tick(.40,packet(8/60)),/Expired/);
  assert.equal(feed.tick(.40).health,'gap');
  assert.equal(feed.tick(.5,packet(.455)).health,'receiving');
});

test('outages are labelled and support expires without any input',()=>{
  const feed=wearable(config);
  let v;
  for(let i=0;i<60;i++){
    v=feed(i/60,i===2?packet(0,110):null);
    if(i===2)assert.ok(v.answer.source);
  }
  assert.equal(v.health,'gap');
  assert.equal(v.answer.source,null);
  const restore=feed(1,packet(.96,100));
  assert.equal(restore.health,'receiving');
  assert.ok(restore.answer.source);
});

test('a line stream can be restarted without persisting earlier geometry or a prior score',()=>{
  const feed=session();
  assert.throws(()=>feed({t:0}),/start/);
  assert.throws(()=>feed({start:config,policy:'armD'}),/root/);
  assert.equal(feed({start:config}).policy,'R');
  assert.equal(feed({t:0}).lane,null);
  assert.ok(feed({t:.034,frame:packet(0)}).lane);
  assert.throws(()=>feed({t:.05,step:3}),/Unexpected/);
  feed({start:config});
  assert.equal(feed({t:0}).answer.source,null);
});

test('one sensor-facing stream exactly reproduces the masked input through a fractional duck',()=>{
  const scene={id:0,positive:false,spec:{cfg:{height:152,speed:109},
    motion:[{s:45,x:-14,duck:9,lean:4}],scene:[]}};
  const u={kind:'walk',wearSeed:1736,offset:1.2,seed:17,ambient:30};
  for(const profile of [profiles.field,profiles.head]){
    const record=capture(scene,u,true,profile);
    const obs=minimal({scene,record},true);
    assert.equal(obs.ticks[34].f.views[0].y,152-(profile.head?10:41));
    assert.ok(obs.ticks.every(t=>!t.p.x&&!t.p.lean&&!t.p.duck));
  }
});

test('optional pulse onsets do not modify the underlying raw answer',()=>{
  const plain=session(),pulse=session();
  pulse({start:config,pulse:'renew'});
  plain({start:config});
  let first;
  for(let i=0;i<16;i++){
    const req={t:i/60,frame:i%4===2?packet((i-2)/60,105):null};
    const {pulseSeconds,...output}=pulse(req);
    assert.deepEqual(output,plain(req));
    if(pulseSeconds){
      first??=i;
      assert.equal(pulseSeconds,5/60);
    }
  }
  assert.equal(first,2);
});

test('a failed route change cannot continue a previous alarm or pulse schedule',()=>{
  const feed=session();
  for(const change of [{start:null},{start:config,policy:'other'},{start:{height:72}}]){
    feed({start:config,pulse:'renew'});
    feed({t:0});
    assert.ok(feed({t:.034,frame:packet(0,100)}).pulseSeconds>0);
    assert.throws(()=>feed(change));
    assert.throws(()=>feed({t:.051}),/start/);
  }
  feed({start:config});
  assert.equal(feed({t:0}).answer.source,null);
});

test('optional five-frame board stream rejects bad rest data and reports applied angles',()=>{
  const depths=Array.from({length:5},()=>Array.from({length:64},(_,i)=>110+.4*(i%8-3.5)));
  const board={pitch:1,yaw:0,roll:0,depths,weight:.5};
  const feed=session(),start=b=>feed({start:{...config,board:b}});
  assert.throws(()=>start({...board,depths:depths.slice(1)}),/five board/);
  assert.throws(()=>start({...board,depths:depths.map(d=>d.map(()=>0))}),/fit rejected/);
  assert.throws(()=>start({...board,weight:.2}),/weight/);
  assert.throws(()=>start({...board,actual:3}));
  const full=start({...board,weight:1}).alignment;
  const half=start(board).alignment;
  assert.ok(Math.abs(half.yaw)>.1);
  assert.equal(half.yaw*2,full.yaw);
  assert.equal(half.pitch,full.pitch);
  const input=receiver({...config,board});
  input.tick(0);
  const v=input.tick(.034,packet(0)).f.views[0];
  assert.equal(v.pitch,6+half.pitch);
  assert.equal(v.yaw,half.yaw);
  assert.equal(feed({start:config}).alignment,undefined);
});
