import test from 'node:test';
import assert from 'node:assert/strict';
import {fresh} from '../occupancy/fresh.mjs';
import {capture} from './stream.mjs';
import {replay} from './peaks.mjs';
import {fastPoint,level} from './ribbon.mjs';
import {relay,tracker,resolve} from './relay.mjs';
import {schema} from './surfaces.mjs';

const cfg={height:176,speed:120,hold:850,delay:100};
const standard={core:3.25,horizon:1.1,cut:.7,credit:.1,caution:.08,relief:.1};
test('deep point is delivered synchronously before reading the occupancy grid',()=>{
  let sequence=[];
  const step=relay(cfg,null,{...standard,margin:0,repeats:3},(v,kind)=>sequence.push(kind));
  const grid=Array(64).fill(0);grid[28]=100;
  const f={t:0,points:[[0,163,125]],get views(){
    sequence.push('grid');return [{fov:45,cols:8,depth:grid}];
  }};
  const p={t:.1,x:0,s:12,duck:0,lean:0};
  const answer=step(p,f);
  assert.equal(answer.source,f.points[0]);
  assert.equal(sequence.shift(),'point');
  assert.ok(sequence.length>0&&sequence.every(a=>a==='grid'));
});

test('standalone relay, shared evidence and immediate lock agree on every delivered tick',()=>{
  const {fields,extras}=schema(true);
  const scene=fresh[2];
  const rec=capture(scene,{kind:'walk',offset:2,seed:4,wearSeed:5,rho:.18,ambient:12},true);
  const obs=replay(scene,rec,'imu:both',true),c=obs.calibration;
  let count=0;
  for(const model of [null,{edge:true,names:fields.concat(extras),quality:true,trees:[1]}]){
    const options={...standard,margin:1.2,repeats:2,lock:true};
    const emitted=[],step=relay(c,model,options,(a,kind)=>emitted.push({a,kind}));
    const shared=tracker(c,model),reference=fastPoint(c);
    for(const {p,f} of obs.ticks){
      const v=step(p,f),base=reference(p,f);
      assert.deepEqual(v,resolve(p,shared(p,f),options));
      if(level(base)>=.45){
        assert.deepEqual(v,base);
        assert.equal(emitted[0].kind,'point');count++;
      }
      assert.equal(emitted.length,+(level(v)>=.45));
      if(emitted.length)assert.equal(emitted.pop().a,v);
    }
  }
  assert.ok(count>0);
});
