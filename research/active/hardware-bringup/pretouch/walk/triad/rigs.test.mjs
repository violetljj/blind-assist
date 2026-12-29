import test from 'node:test';
import assert from 'node:assert/strict';
import {defaults,origin} from '../run.mjs';
import {station} from '../mounts/cases.mjs';
import {createToF} from '../tof.mjs';
import {createFeedback} from '../sense.mjs';
import {division,makeRig} from './rigs.mjs';

const cfg={...defaults,mount:'dual',split:6};
const at=t=>({...origin(),s:cfg.speed*t,t});
const alarm=f=>Math.max(f.left,f.right)>=.45;

test('zero split reproduces station anchors and both original 8×8 depth packets',()=>{
  const pose={...at(.2),x:-4,lean:12,duck:8};
  const scene=[{x:0,y:146,s:180,w:80,h:24,d:6}];
  for(const mount of ['chest','pair','dual']){
    const c={...defaults,mount};
    assert.deepEqual(makeRig(c,pose),station(c,pose));
    const sample=rig=>createToF(c,scene,rig)(pose,3,[at(.18),pose]);
    assert.deepEqual(sample(makeRig),sample(station));
  }
});

test('square optics; reversing signed half-split swaps angles, not positions',()=>{
  for(const res of [4,8,16])for(const mount of ['pair','dual']){
    const views=split=>makeRig({...cfg,mount,res,split,fov:70},origin());
    const [l,r]=views(12);
    assert.deepEqual([l.pitch,r.pitch],[18,-6]);
    assert.deepEqual(views(-12),[{...l,pitch:-6},{...r,pitch:18}]);
    for(const v of [l,r])assert.deepEqual([v.fov,v.vfov,v.cols,v.rows],[45,45,res,res]);
  }
});

// Sparse synthetic packets isolate the hand-off from the optical model.
const target=[0,162.5,140];
function packet(c,t,scout=[],verifier=[]){
  const ordered=c.split>0?[verifier,scout]:[scout,verifier];
  const views=makeRig(c,at(t)).map((view,i)=>{
    const depth=new Float32Array(64);
    ordered[i].forEach((p,j)=>depth[4+3*j]=p[2]-view.s);
    return {...view,depth};
  });
  return {t,views,points:ordered.flat()};
}

test('delayed scout→verifier works for both signs; source is the later measurement',()=>{
  for(const split of [6,-6]){
    const c={...cfg,split},step=division(c),t=4/15;
    const earlier=packet(c,0,[[40,150,180],[3,166,146]]);
    const later=packet(c,t,[],[target]);
    const before=structuredClone([earlier,later]);
    assert.equal(step(at(.1),earlier).source,null);
    assert.equal(step(at(.2),null).source,null);
    const f=step(at(.1+t),later);
    assert.ok(alarm(f));
    assert.equal(f.part,'head');
    assert.equal(f.source,target);
    assert.equal(f.captured,t);
    assert.deepEqual([earlier,later],before);
    assert.ok(alarm(step(at(.4),null)));
    assert.equal(step(at(1.4),null).source,null);
  }
});

test('identical near point scores only after a spatially compatible earlier scout',()=>{
  const t=4/15,near=packet(cfg,t,[],[target]);
  assert.ok(alarm(createFeedback(cfg,false)(at(t+.1),near)));
  for(const first of [[],[[25,162.5,140]],[[0,184,140]],[[0,162.5,160]]]){
    const step=division(cfg);
    step(at(.1),packet(cfg,0,first,[target]));
    assert.equal(step(at(t+.1),near).source,null);
  }
});

test('same-frame overlap, replayed packets, future and expired scouts cannot verify',()=>{
  const c={...cfg,split:-6},step=division(c);
  const both=packet(c,0,[target],[target]);
  step(at(.1),both);
  assert.equal(step(at(.35),both).source,null);
  const next=division(c);
  next(at(.1),packet(c,.2,[target]));
  next(at(.2),packet(c,.1));
  next(at(.2),packet(c,0,[target]));
  assert.equal(next(at(.35),packet(c,.25,[],[target])).source,null);
  const stale=division(c),p=[0,162.5,149];
  stale(at(.1),packet(c,0,[p]));
  assert.equal(stale(at(.1+7/15),packet(c,7/15,[],[p])).source,null);
});

test('late fallback accepts either eye, but never invents a missing point',()=>{
  for(const [scout,verifier] of [[[target],[]],[[],[target]]]){
    const step=division(cfg);
    assert.equal(step(at(.5),packet(cfg,.4)).source,null);
    const f=step(at(.1+7/15),packet(cfg,7/15,scout,verifier));
    assert.ok(alarm(f));
    assert.equal(f.source,target);
  }
});

test('actual 15 Hz ToF packets can hand off a broad surface before fallback at 60 Hz',()=>{
  const scene=[{x:0,y:157,s:222,w:90,h:36,d:4}];
  for(const split of [6,-6]){
    const c={...cfg,split,noise:false},sense=createToF(c,scene,makeRig),step=division(c);
    let early=false;
    for(let i=0;i<80;i++){
      const now=at(i/60+c.delay/1000);
      const f=step(now,i%4?null:sense(at(i/60),i/4));
      if(alarm(f)){
        early=f.source[2]-now.s>13+c.speed*.65;
        break;
      }
    }
    assert.ok(early);
  }
});
