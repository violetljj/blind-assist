import test from 'node:test';
import assert from 'node:assert/strict';
import {prepare,LEAD} from '../engine.mjs';
import {logPath} from '../run.mjs';
import {scenes} from '../triad/scenes.mjs';
import {fresh} from '../occupancy/fresh.mjs';
import {exam} from './exam.mjs';

const face=o=>o.s-o.d/2;
const geometry=({scene:[o]})=>[o.x,o.y,o.s,o.w,o.h,o.d].join(':');
const walk=({cfg,motion})=>JSON.stringify([cfg.height,cfg.speed,motion]);

test('exam: no reused walk or solid; within each pair only target X or Y differs',()=>{
  assert.equal(exam.length,192);
  assert.equal(new Set(exam.map(r=>r.family)).size,16);
  const previous=[...scenes,...fresh];
  const walks=new Set(previous.map(r=>walk(r.spec)));
  const solids=new Set(previous.map(r=>geometry(r.spec)));
  for(let i=0;i<exam.length;i+=2){
    const [p,n]=exam.slice(i,i+2);
    assert.deepEqual([p.id,n.id,p.positive,n.positive],[i,i+1,true,false]);
    for(const r of [p,n]){
      assert.equal(r.group,i<96?'transfer':i<144?'gap':'novel');
      assert.equal(r.family,exam[i-i%12].family);
      if(i<144)assert.equal(r.family,fresh[Math.floor(i/12)*8].family);
      assert.equal(r.variant,i/2%6);
      const key=geometry(r.spec);
      assert.ok(!solids.has(key),key);
      solids.add(key);
    }
    const [target,...fixed]=p.spec.scene,[other,...rest]=n.spec.scene;
    assert.equal(target.id,'target');
    const path=walk(p.spec);
    assert.ok(!walks.has(path),path);
    walks.add(path);
    assert.deepEqual(p.spec.cfg,n.spec.cfg);
    assert.deepEqual(p.spec.motion,n.spec.motion);
    assert.deepEqual(fixed,rest);
    const moves=Object.keys(target).filter(k=>target[k]!==other[k]);
    assert.equal(moves.length,1);
    assert.ok(['x','y'].includes(moves[0]));
    assert.deepEqual({...target,[moves[0]]:other[moves[0]]},other);
  }
});

test('exam: all target edits isolated and solid separations exceed two 6 cm bands',()=>{
  let min=Infinity;
  for(const {spec,id,group} of exam){
    const {objects}=prepare({...spec,edit:{target:{rho:.04}}},false);
    const [target,...rest]=objects;
    assert.equal(target.rho,.04);
    assert.ok(face(target)+target.d<400);
    if(group==='gap')assert.ok(rest.length);
    if(group==='novel')assert.equal(rest.length,2);
    for(const [i,o] of rest.entries()){
      assert.equal(o.rho,spec.scene[i+1].rho);
      if(o.id!=='back')assert.ok(face(o)+o.d<400);
      for(const b of objects.slice(0,i+1)){
        const sep=Math.hypot(...[['x','w'],['y','h'],['s','d']].map(([u,d])=>
          Math.max(0,Math.abs(o[u]-b[u])-(o[d]+b[d])/2)));
        assert.ok(sep>12,'scene '+id);
        min=Math.min(min,sep);
      }
    }
  }
  assert.equal(min,13);
});

test('exam: real gaps, partial foreground occlusion and four distinct new structures',()=>{
  for(const {spec,id,positive} of exam){
    const [a,b,c]=spec.scene;
    const x=spec.motion==='straight'?0:spec.motion.at(-1).x;
    switch(Math.floor(id/12)){
      case 8:case 11:{
        assert.equal(face(a),face(b));
        const edges=[a,b].map(o=>o.x-Math.sign(o.x-x)*o.w/2);
        assert.ok(Math.min(...edges)<=x&&x<=Math.max(...edges));
        if(!positive)assert.ok(edges.every(e=>Math.abs(e-x)>10));
        break;
      }
      case 10:{
        // Two straight-line checks only; not a sensor model or visibility guarantee.
        const ratio=(face(b)-16)/(face(a)-16),y0=spec.cfg.height-41;
        const crosses=xx=>Math.abs(xx*ratio-b.x)<b.w/2;
        const sign=Math.sign(a.x);
        assert.ok(Math.abs(y0+ratio*(a.y-y0)-b.y)<b.h/2);
        assert.ok(crosses(sign*40)&&Math.abs(sign*40-a.x)<a.w/2);
        if(positive)assert.ok(!crosses(a.x-sign*a.w/2));
        break;
      }
      case 12:
        assert.ok(face(b)<face(a)&&face(a)<face(c));
        assert.ok((a.x-x)*(b.x-x)<0&&(a.x-x)*(c.x-x)<0);
        break;
      case 13:
        assert.ok(Math.abs(a.x-x)<a.w/2&&(b.x-x)*(c.x-x)<0);
        break;
      case 14:
        assert.ok(face(b)<face(a)&&face(a)<face(c));
        assert.ok([a,b,c].every(o=>o.h<=4&&Math.sign(o.x-x)===Math.sign(a.x-x)));
        break;
      case 15:
        assert.ok(face(b)===face(c)&&face(b)<face(a)&&b.y-b.h/2>spec.cfg.height);
        break;
    }
  }
});

test('exam: continuous first contact, no late motion and coverage of 15 Hz phase',()=>{
  const counts={},phases={};
  for(const {spec,id,positive,group} of exam){
    const {cfg,objects,poses}=prepare(spec);
    const log=logPath(cfg,objects);
    let prev=poses[0],settled=0;
    for(const p of poses){
      if(p.s>400+1e-8)break;
      if(p.x!==prev.x||p.duck!==prev.duck||p.lean!==prev.lean)settled=p.t;
      log.add(p);
      prev=p;
    }
    assert.ok(prev.s>=400-cfg.speed/60-1e-7);
    assert.ok(log.events.every(e=>e.id==='target'));
    const hit=log.events[0];
    assert.equal(!!hit,positive,'scene '+id);
    if(!hit)continue;
    assert.ok(hit.t-settled>=Math.max(LEAD,.9),'late change in '+id);
    counts[group]??={head:0,left:0,right:0};
    phases[group]??=[0,0,0,0];
    counts[group][hit.part]++;
    phases[group][Math.floor(60*hit.t)%4]++;
  }
  assert.deepEqual(counts,{transfer:{head:36,left:6,right:6},gap:{head:18,left:3,right:3},
    novel:{head:12,left:6,right:6}});
  assert.deepEqual(phases,{transfer:[10,9,18,11],gap:[6,9,2,7],novel:[8,4,5,7]});
});
