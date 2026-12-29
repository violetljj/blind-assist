import test from 'node:test';
import assert from 'node:assert/strict';
import {prepare} from '../engine.mjs';
import {logPath} from '../run.mjs';
import {randomPairs} from './random.mjs';

test('seeded, prefix-stable and locally reproducible, including seed zero',()=>{
  assert.deepEqual(randomPairs(0,0),[]);
  const first=randomPairs(17,0);
  assert.notDeepEqual(first,randomPairs(17,0xffffffff));
  assert.deepEqual(first,randomPairs(40,0).slice(0,34));
  for(const n of [-1,NaN,1.5])assert.throws(()=>randomPairs(n,1),RangeError);
  for(const s of [-1,undefined,1.5,2**32])assert.throws(()=>randomPairs(1,s),RangeError);
});

const scenes=randomPairs(360,91723);
const axes=[['x','w'],['y','h'],['s','d']];
const separation=(a,b)=>Math.hypot(...axes.map(([k,d])=>
  Math.max(0,Math.abs(a[k]-b[k])-(a[d]+b[d])/2)));

test('matched pairs: one translated coordinate, no size, material or path shortcut',()=>{
  assert.equal(scenes.length,720);
  for(let i=0;i<scenes.length;i+=2){
    const a=scenes[i],b=scenes[i+1];
    assert.equal(a.id,i);
    assert.equal(b.id,i+1);
    assert.equal(a.positive,true);
    assert.equal(b.positive,false);
    assert.equal(a.group,'random');
    assert.equal(a.group,b.group);
    assert.equal(a.family,b.family);
    assert.equal(a.variant,i/2);
    assert.equal(b.variant,i/2);
    const [hit,...back]=a.spec.scene,[miss,...other]=b.spec.scene;
    assert.equal(hit.id,'target');
    const changes=Object.keys(hit).filter(k=>hit[k]!==miss[k]);
    assert.equal(changes.length,1);
    const [axis]=changes;
    assert.ok(axis==='x'||axis==='y');
    assert.deepEqual({...hit,[axis]:miss[axis]},miss);
    assert.deepEqual(a.spec.cfg,b.spec.cfg);
    assert.deepEqual(a.spec.motion,b.spec.motion);
    assert.deepEqual(back,other);
    assert.notEqual(a.spec.cfg,b.spec.cfg);
    if(Array.isArray(a.spec.motion))assert.notEqual(a.spec.motion[0],b.spec.motion[0]);
    for(const [j,box] of back.entries()){
      assert.notEqual(box,other[j]);
      assert.ok(separation(hit,box)>12&&separation(miss,box)>12);
    }
    for(const box of [hit,...back])assert.ok(box.rho>=.01&&box.rho<=.95);
  }
});

test('both specs independently pass the v2 continuous contact judge out to 400 cm',()=>{
  const parts=new Set();
  for(const {id,positive,spec} of scenes){
    const {cfg,objects,poses}=prepare(spec),log=logPath(cfg,objects);
    for(const p of poses){
      if(p.s>400)break;
      log.add(p);
    }
    assert.equal(Boolean(log.events.length),positive,'scene '+id);
    assert.ok(log.events.every(e=>e.id==='target'));
    if(!positive)continue;
    const [first,next]=log.events;
    assert.ok(!next||next.t>first.t+1e-8);
    parts.add(first.part);
  }
  for(const k of ['head','left','right'])assert.ok(parts.has(k));
});

test('balanced catalogue includes true gaps, thin dark rods, central hits and near/far misses',()=>{
  const groups=new Set(),conditions=new Set();
  for(let i=0;i<scenes.length;i+=24)
    assert.equal(new Set(scenes.slice(i,i+24).map(s=>s.family)).size,12);
  for(const {id,positive,spec,family} of scenes){
    if(!positive)continue;
    groups.add(family);
    const [a,b]=spec.scene;
    const alt=scenes[id+1].spec.scene[0];
    const waypoints=Array.isArray(spec.motion)?spec.motion:[];
    if(waypoints.length===2)conditions.add('late drift');
    if(family==='同深双悬臂'){
      assert.equal(a.s,b.s);
      assert.equal(a.d,b.d);
      assert.equal(a.y,b.y);
      assert.equal(a.h,b.h);
      assert.ok(Math.abs(a.x-b.x)>(a.w+b.w)/2+12);
    }
    if(family==='细暗悬杆')assert.ok(a.h<=4&&a.rho<=.12);
    if(a.y!==alt.y&&waypoints.length!==2){
      const H=spec.cfg.height-(waypoints[0]?.duck??0);
      const inset=H-(a.y-a.h/2),clearance=alt.y-alt.h/2-H;
      if(inset<=3)conditions.add('clip');
      if(inset>=14)conditions.add('central');
      if(clearance<=3)conditions.add('near miss');
      if(clearance>=12)conditions.add('far miss');
    }
  }
  assert.equal(groups.size,12);
  assert.equal(conditions.size,5);
});
