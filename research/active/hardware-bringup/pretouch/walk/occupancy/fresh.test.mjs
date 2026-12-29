import test from 'node:test';
import assert from 'node:assert/strict';
import {prepare,LEAD} from '../engine.mjs';
import {logPath} from '../run.mjs';
import {scenes} from '../triad/scenes.mjs';
import {fresh} from './fresh.mjs';

const face=o=>o.s-o.d/2;
const fingerprint=({scene:[o]})=>[o.x,o.y,o.s,o.w,o.h,o.d].join(':');
const prior=new Set(scenes.map(r=>fingerprint(r.spec)));

test('fresh: 48 unique pairs; only the target moves on one axis',()=>{
  assert.equal(fresh.length,96);
  assert.equal(new Set(fresh.map(r=>r.family)).size,12);
  const targets=new Set();
  for(let i=0;i<fresh.length;i+=2){
    const [p,n]=fresh.slice(i,i+2);
    assert.deepEqual([p.id,n.id,p.positive,n.positive],[i,i+1,true,false]);
    for(const r of [p,n]){
      assert.equal(r.group,i<64?'transfer':'gap');
      assert.equal(r.variant,(i/2)%4);
      assert.equal(r.family,fresh[i-i%8].family);
      const key=fingerprint(r.spec);
      assert.ok(!prior.has(key)&&!targets.has(key),key);
      targets.add(key);
    }
    const [target,...back]=p.spec.scene,[alt,...others]=n.spec.scene;
    assert.equal(target.id,'target');
    assert.deepEqual(p.spec.cfg,n.spec.cfg);
    assert.deepEqual(p.spec.motion,n.spec.motion);
    assert.deepEqual(back,others);
    const changes=Object.keys(target).filter(k=>target[k]!==alt[k]);
    assert.equal(changes.length,1);
    assert.ok(['x','y'].includes(changes[0]));
    assert.deepEqual({...target,[changes[0]]:alt[changes[0]]},alt);
  }
});

test('fresh: all objects are disjoint even with two 6 cm attribution bands',()=>{
  let min=Infinity;
  for(const {spec,id,group} of fresh){
    const {objects}=prepare({...spec,edit:{target:{rho:.04}}},false);
    const [target,...others]=objects;
    assert.equal(target.rho,.04);
    assert.ok(face(target)+target.d<400);
    if(group==='gap')assert.ok(others.length);
    for(const [k,o] of others.entries()){
      assert.equal(o.rho,spec.scene[k+1].rho);
      for(const b of objects.slice(0,k+1)){
        const separation=Math.hypot(...[['x','w'],['y','h'],['s','d']].map(([u,d])=>
          Math.max(0,Math.abs(o[u]-b[u])-(o[d]+b[d])/2)));
        assert.ok(separation>12,'scene '+id);
        min=Math.min(min,separation);
      }
    }
  }
  assert.equal(min,15);
});

test('fresh: opening is physical and near panel occlusion is partial on contact paths',()=>{
  for(const {spec,id,positive} of fresh.slice(64)){
    const [target,other]=spec.scene;
    if(id<72||id>=88){
      assert.equal(face(target),face(other));
      const endX=spec.motion==='straight'?0:spec.motion.at(-1).x;
      const edges=[target,other].map(o=>o.x-Math.sign(o.x-endX)*o.w/2);
      assert.ok(Math.min(...edges)<endX&&endX<Math.max(...edges));
      if(!positive)assert.ok(edges.every(x=>Math.abs(x-endX)>10));
    }
    if(id>=80&&id<88){
      // Straight line from the original chest optical centre, not a sensor simulation.
      const f=(face(other)-16)/(face(target)-16);
      const y0=spec.cfg.height-41,y=y0+f*(target.y-y0);
      const side=Math.sign(target.x);
      const inside=x=>Math.abs(f*x-other.x)<other.w/2;
      assert.ok(Math.abs(y-other.y)<other.h/2);
      assert.ok(inside(side*40)&&Math.abs(side*40-target.x)<target.w/2);
      if(positive)assert.ok(!inside(target.x-side*target.w/2));
    }
  }
});

test('fresh: both groups have full phase coverage and no late pose change',()=>{
  const counts={transfer:{head:0,left:0,right:0},gap:{head:0,left:0,right:0}};
  const phases={transfer:[0,0,0,0],gap:[0,0,0,0]};
  for(const {spec,id,positive,group} of fresh){
    const {cfg,poses,objects}=prepare(spec);
    const path=logPath(cfg,objects);
    let prev=poses[0],settled=0;
    for(const p of poses){
      if(p.s>400+1e-8)break;
      if(p.x!==prev.x||p.duck!==prev.duck||p.lean!==prev.lean)settled=p.t;
      path.add(p);
      prev=p;
    }
    assert.ok(prev.s>=400-cfg.speed/60-1e-7);
    assert.ok(path.events.every(e=>e.id==='target'));
    const hit=path.events[0];
    assert.equal(!!hit,positive,'scene '+id);
    if(!hit)continue;
    assert.ok(hit.t-settled>=Math.max(LEAD,1.1));
    counts[group][hit.part]++;
    phases[group][Math.floor(60*hit.t)%4]++;
  }
  assert.deepEqual(counts,{transfer:{head:24,left:4,right:4},gap:{head:12,left:2,right:2}});
  assert.deepEqual(phases,{transfer:[6,7,8,11],gap:[3,4,5,4]});
});
