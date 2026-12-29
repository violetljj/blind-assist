import {test} from 'node:test';
import assert from 'node:assert/strict';
import {courses,generate,step,demoTarget,collide} from './course.mjs';

const cfg={length:1200,height:176,speed:110};
const origin=Object.freeze({t:0,s:0,x:0,lean:0,duck:0});
const near=(a,b,tol=1e-8)=>assert.ok(Math.abs(a-b)<tol,a+' differs from '+b);

function checkCourse(objects){
  assert.equal(new Set(objects.map(o=>o.id)).size,objects.length);
  for(const o of objects){
    assert.equal(typeof o.id,'string');
    assert.ok(typeof o.name==='string'&&o.name.length>0);
    for(const [k,a,b] of [['x',-140,140],['y',80,210],['s',120,1100],
                         ['w',2,280],['h',1,120],['d',2,220]]){
      assert.ok(Number.isInteger(o[k])&&a<=o[k]&&o[k]<=b);
    }
  }
}

function traverse(objects,target,config=cfg){
  let prev=origin,steps=0;
  const first=new Map();
  while(prev.s<config.length){
    const next=step(prev,target(prev.s),config);
    for(const hit of collide(config,objects,prev,next)){
      if(!first.has(hit.id))first.set(hit.id,hit);
    }
    prev=next;steps++;
    if(steps>1500)assert.fail('step did not reach finish');
  }
  assert.equal(steps,Math.ceil(config.length*60/config.speed));
  near(prev.t,config.length/config.speed);
  assert.equal(prev.s,config.length);
  return [...first.values()];
}

test('60 Hz pose is rate-limited, bounded and stops on the exact finish line',()=>{
  const target={x:999,lean:-999,duck:999};
  let p=step(origin,target,cfg);
  near(p.t,1/60);near(p.s,110/60);
  near(p.x,85/60);near(p.lean,-45/60);near(p.duck,70/60);
  for(let i=0;i<100;i++)p=step(p,target,cfg);
  assert.deepEqual([p.x,p.lean,p.duck],[80,-13,40]);
  for(let i=0;i<150;i++)p=step(p,{x:-100,lean:100,duck:-100},cfg);
  assert.deepEqual([p.x,p.lean,p.duck],[-80,13,0]);
  const last=step({...origin,s:1199.9},target,cfg);
  near(last.t,.1/110);near(last.x,85*.1/110);assert.equal(last.s,1200);
  assert.deepEqual(step(last,{duck:0},cfg),last);
});

test('8 editable presets, unsteered positive and blank negative controls',()=>{
  assert.equal(courses.length,8);
  for(const course of courses)checkCourse(course.objects);
  const hits=traverse(courses[0].objects,()=>origin);
  assert.deepEqual(hits.map(h=>h.part),['head','left','head','right']);
  assert.deepEqual(traverse(courses.at(-1).objects,()=>origin),[]);
  assert.deepEqual(traverse(courses[6].objects,s=>({lean:s<590?13:-13})),[]);
});

test('demo clears the introductory course from 50 through 180 cm/s',()=>{
  for(const speed of [50,60,90,110,140,170,180]){
    assert.deepEqual(traverse(courses[0].objects,demoTarget,{...cfg,speed}),[]);
  }
});

test('continuous collision survives a step across multiple thin objects and a tangent',()=>{
  const obstacle={...courses[0].objects[0],d:2};
  const tangent={...obstacle,id:'tangent',x:68,s:150};
  const miss={...tangent,id:'miss',x:69};
  const end={...origin,s:500,t:5};
  const hits=collide(cfg,[miss,obstacle,tangent],origin,end);
  assert.deepEqual(hits.map(h=>h.id),['tangent','o1']);
  near(hits[0].t,1.49,1e-7); // The tangent is a double root over a 500 cm sweep.
  near(hits[1].t,(264-11*Math.sqrt(.75))/100);
  assert.deepEqual(hits[1].point,[5,162.5,264]);
  const same=collide(cfg,[obstacle],{...origin,s:265},{...origin,s:265});
  assert.equal(same.length,1);near(same[0].t,0);
});

test('an identical return relative to the front edge clears the short bar only',()=>{
  for(const box of courses[1].objects){
    const front=box.s-box.d/2;
    const a={...origin,s:front+45,lean:-12};
    const b={...origin,s:front+90,lean:0,t:.5};
    const hits=collide(cfg,[box],a,b);
    if(box.d===16)assert.deepEqual(hits,[]);
    else{
      assert.equal(hits.length,1);assert.equal(hits[0].part,'head');
      near(hits[0].t,1/3);
    }
  }
});

test('seeded courses are reproducible and admit an explicit geometric route',()=>{
  assert.deepEqual(generate(17),generate(17));
  assert.notDeepEqual(generate(17),generate(18));
  for(let seed=0;seed<100;seed++){
    const objects=generate(seed);
    checkCourse(objects);
    assert.equal(objects.length,4);
    // Witness only; this is an omniscient test driver, not an online algorithm.
    const route=s=>{
      const o=objects.find(b=>s<=b.s+b.d/2+13);
      return o?.x?{x:-Math.sign(o.x)*36,lean:0,duck:0}:{x:0,lean:0,duck:40};
    };
    assert.deepEqual(traverse(objects,route,{...cfg,speed:180,height:195}),[]);
  }
});
