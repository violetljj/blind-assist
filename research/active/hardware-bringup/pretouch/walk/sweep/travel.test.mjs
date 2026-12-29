import {test} from 'node:test';
import assert from 'node:assert/strict';
import {closingSpeed} from './travel.mjs';
import {replay} from './evaluate.mjs';
import {course} from './stream.mjs';
import {worldPolicies} from './blind-body.mjs';

function frame(t,speed,empty=false){
  const c=Array(64).fill(0);
  if(!empty)c[19]=c[20]=300-speed*t;
  return {t,depth:c};
}
test('flat reflector estimates closing rate, not absolute trajectory location',()=>{
  const rate=closingSpeed();
  function measure(i,blank=false){
    const raw=frame(i/15,87,blank);
    const view={depth:raw.depth,s:NaN,x:NaN,y:NaN,pitch:0,roll:0,yaw:0};
    return rate({t:raw.t,views:[view]});
  }
  for(let i=0;i<6;i++)assert.equal(measure(i,true),120);
  let actual;
  for(let i=6;i<20;i++)actual=measure(i);
  assert.ok(Math.abs(actual-87)<=.5);
  assert.throws(()=>measure(16),/Invalid/);
});

test('changing the hidden walk speed cannot change estimates with identical observations',()=>{
  const {poses}=course({spec:{cfg:{speed:100},scene:[]}});
  const frames=Array.from({length:20},(_,i)=>({raw:frame(poses[i*4].t,94)}));
  const rec={unit:{},frames};
  const get=speed=>replay({spec:{cfg:{speed},scene:[]}},rec,'fixed/straight+flow');
  const a=get(100),b=get(147);
  assert.deepEqual(a.calibration,b.calibration);
  let moved=false;
  for(let i=0;i<90;i++){
    const u=a.ticks[i],v=b.ticks[i];
    assert.deepEqual(u.p,v.p);
    if(!u.f)continue;
    assert.deepEqual(u.f,v.f);
    const answer={source:u.f.points[0],captured:u.f.t};
    const support=worldPolicies(a,{test:()=>()=>answer}).test()();
    assert.ok(Math.abs(support.source[2]-answer.source[2]-a.origins.get(u.f.t)[2])<1e-8);
    moved||=u.p.rate<100;
  }
  assert.ok(moved);
});
