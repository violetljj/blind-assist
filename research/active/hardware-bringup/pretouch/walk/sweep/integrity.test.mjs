// Independent invariants. Tiny hand-built packets, not a new evaluation set.
import {test} from 'node:test';
import assert from 'node:assert/strict';
import {fresh} from '../occupancy/fresh.mjs';
import {score} from '../occupancy/harness.mjs';
import {course,replay} from './stream.mjs';
import {surfaces,fields,extras} from './surfaces.mjs';
import {lanes} from './lanes.mjs';
import {ribbon,level} from './ribbon.mjs';

function packet(i){
  const t=course(scene).poses[4*i].t,depth=new Float32Array(64),signal=new Float32Array(64);
  for(const k of [18,19,20,21]){
    depth[k]=129-i*6;
    signal[k]=k*12+i;
  }
  const imu={pitch:6+i*.3,roll:1,yaw:-1};
  return {raw:{t,depth,signal},imu,actual:{...imu,x:2,y:128,s:22+6*i,t}};
}

const scene=fresh[0],frames=Array.from({length:6},(_,i)=>packet(i));
const record={unit:{},frames};

test('audit: attitude truth cannot influence fixed/start/imu; only diagnostics use truth',()=>{
  const altered=structuredClone(record);
  for(const frame of altered.frames)Object.assign(frame.actual,{pitch:20,roll:-10,yaw:13,x:12});
  for(const mode of ['fixed','start','imu','attitude','oracle']){
    const a=replay(scene,record,mode,true).ticks,b=replay(scene,altered,mode,true).ticks;
    if(mode==='attitude'||mode==='oracle')assert.notDeepEqual(a,b);
    else assert.deepEqual(a,b);
  }
});

test('audit: same packets imply identical depth features with/without return branch',()=>{
  const {calibration:cfg,ticks}=replay(scene,record,'imu',true);
  const a=surfaces(cfg),b=surfaces(cfg,true);
  const noSignal=structuredClone(record);
  for(const {raw} of noSignal.frames)
    Object.defineProperty(raw,'signal',{get(){throw Error('signal accessed')}});
  const clean=replay(scene,noSignal,'imu').ticks;
  let n=0;
  for(const [i,{p,f}] of ticks.entries()){
    const left=a(p,clean[i].f),right=b(p,f);
    assert.equal(left.length,right.length);
    for(const [k,q] of left.entries()){
      assert.deepEqual(q.inputs,right[k].inputs.slice(0,fields.length));
      assert.equal(right[k].inputs.length,fields.length+extras.length);
      assert.ok(right[k].inputs[fields.length]>0);
      n++;
    }
  }
  assert.ok(n>=4);
});

test('audit: invalid packets do not affect causal outputs or touch the payload',()=>{
  const {calibration:cfg,ticks}=replay(scene,record,'imu',true);
  const ranked=quality=>c=>ribbon(c,
    {names:quality?[...fields,...extras]:fields,quality,trees:[2]},
    {guard:'aux',horizon:1.15,cut:.5});
  for(const make of [lanes,ranked(false),ranked(true)]){
    const a=make(cfg),b=make(cfg),seen=new Set(),out=[];
    let last=-1;
    for(const [i,{p,f}] of ticks.entries()){
      if(f){seen.add(f.t);last=f.t}
      const invalid={t:i%2||last<0?p.t+.1:last,get points(){throw Error('unexpected read')},
        get views(){throw Error('unexpected read')}};
      const x=a(p,f),y=b(p,f??invalid);
      assert.deepEqual(x,y);
      if(level(y)>=.45){
        assert.ok(seen.has(y.captured)&&y.captured<=p.t-.1+1e-8);
        out.push([y,structuredClone(y)]);
      }
    }
    assert.ok(out.length);
    for(const [after,before] of out)assert.deepEqual(after,before);
  }
});

test('audit: unrelated early alert cannot count, ambiguous support never earns credit',()=>{
  const boxes=['near','target'].map((id,k)=>({id,x:0,y:150,s:120+14*k,w:12,h:8,d:2}));
  const ticks=[.1,.2,.3].map(t=>({p:{t},f:{t:t-.1,points:[[0,150,120],[0,150,134]]}}));
  const obs={scene:{positive:true},stop:1,hit:{id:'target',part:'head'},ticks,boxes};
  const at=depths=>()=>((p,f)=>({left:.45,right:0,source:[0,150,depths[Math.round(10*p.t)-1]],
    captured:f.t,part:'head'}));
  const [just,late,miss]=score(obs,{
    just:at([120,134,134]),late:at([120,127,134]),miss:at([120,127,127])
  });
  assert.equal(just.firstId,'near');
  assert.equal(just.first,.1);
  assert.equal(just.related,.2);
  assert.equal(just.outcome,'timely');
  assert.equal(late.outcome,'late');
  assert.equal(late.related,.3);
  assert.equal(miss.related,null);
  assert.equal(miss.outcome,'unmatched');
  assert.equal(miss.bursts,1);
});
