import test from 'node:test';
import assert from 'node:assert/strict';
import {schema} from './surfaces.mjs';
import {relay} from './relay.mjs';
import {DEPTH} from './choices.mjs';
import {enclosed,scheduled,recheck} from './dispatch.mjs';
import {fresh} from '../occupancy/fresh.mjs';
import {capture} from './stream.mjs';
import {replay} from './evaluate.mjs';
import {profiles} from './acquisition.mjs';

test('whole-cell test rejects a coarse centre inside the head but keeps a close interior',()=>{
  const p={t:.1,x:0,s:12,duck:0,lean:0},cfg={height:176,speed:120};
  const f={t:0,views:[{x:0,y:135,s:16,fov:45,cols:8}]};
  const answer={source:[4,162.5,146],captured:0,part:'head'};
  assert.equal(enclosed(p,f,cfg,answer,.5),true);
  assert.equal(enclosed(p,f,cfg,answer),false);
  assert.equal(enclosed(p,f,cfg,{...answer,source:[4,162.5,84]}),true);
});

test('no-lag P=A plus old gate; delayed assistant can only release already-computed answers',()=>{
  const scene=fresh[2],record=capture(scene,{kind:'walk',seed:7,wearSeed:2,
    rho:.6,offset:2,ambient:4,id:scene.id},true,profiles.four);
  const {calibration:cfg,ticks}=replay(scene,record,'imu:both/straight@33+sync');
  const model={names:schema(true).fields,quality:false,edge:true,trees:[2]};
  const ref=relay(cfg,model,DEPTH),aux=relay(cfg,model,{...DEPTH,bypass:false});
  const make=(branch,lag,emit)=>scheduled(cfg,model,DEPTH,{lag,branch},emit);
  const baseline=make('P',0),late=make('A',4),history=[],events=[];
  const live=make('C',4,(v,stage)=>events.push({v,stage}));
  for(const {p,f} of ticks){
    assert.deepEqual(baseline(p,f),ref(p,f));
    const now=aux(p,f);
    const delayed=late(p,f);
    if(history.length<4)assert.equal(delayed.source,null);
    else assert.deepEqual(delayed,history.at(-4));
    history.push(now);
    const out=live(p,f);
    if(out.source){
      const last=events.at(-1);
      assert.strictEqual(last.v,out);
      if(last.stage==='occupancy')assert.deepEqual(out,delayed);
    }
  }
  assert.ok(events.some(e=>e.stage==='point'));
  assert.ok(events.some(e=>e.stage==='occupancy'));
});

test('delivered map can cross the horizon before a delayed alert, without touching newer results',()=>{
  const p={x:0,s:120,t:1,lean:0,duck:0};
  const q={x:0,s:112,t:1-4/60,lean:0,duck:0};
  const quiet={source:null,left:0,right:0};
  const queue=Array(5);
  const c={x:2,y:167,s:252,t:.8,part:'head',inputs:Array(42).fill(0)};
  queue[4]={p:q,t:q.t,options:[{ttl:1.14,c,confidence:.95}],answer:quiet};
  Object.defineProperty(queue,1,{get(){throw Error('undelivered update read')}});
  const state={quick:{fast:{source:[0,1,2]}},p,queue,aux:{...DEPTH,bypass:false},speed:120};
  const act=branch=>recheck(state,{branch,lag:4});
  assert.equal(act('fifo').source,null);
  assert.deepEqual(act('map').source,[2,167,252]);
  assert.equal(act('auto').captured,.8);
  assert.equal(recheck(state,{branch:'auto',lag:-1}),state.quick.fast);
  assert.equal(recheck({...state,p:{...p,x:5}},{branch:'auto',lag:4}).source,null);
});
