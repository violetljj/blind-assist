import test from 'node:test';
import assert from 'node:assert/strict';
import {lanes} from './lanes.mjs';
import {rig} from '../sense.mjs';

const cfg={height:176,speed:180,pitch:6,hold:850,delay:100,mount:'chest',res:8,fov:45};
const pose=t=>({t,s:t*cfg.speed,x:0,lean:0,duck:0});
const active=o=>Math.max(o.left,o.right)>=.45;

// Project the supplied axial zone depths to world points. The policy cannot
// use a pitch-only reconstruction instead of the delivered calibration.
function packet(entries,{pitch=6,yaw=0,roll=0}={}){
  const [v]=rig({...cfg,pitch},pose(0)),depth=Array(64).fill(0),points=[];
  const step=Math.tan(Math.PI/8)/4;
  function rotate(x,y,deg){
    const a=deg*Math.PI/180;
    return [x*Math.cos(a)-y*Math.sin(a),x*Math.sin(a)+y*Math.cos(a)];
  }
  for(const [k,d] of entries){
    depth[k]=d;
    let [x,y]=rotate((k%8-3.5)*step*d,(3.5-(k>>3))*step*d,roll);
    let s;
    [s,y]=rotate(d,y,pitch);
    [s,x]=rotate(s,x,yaw);
    points.push(Object.freeze([v.x+x,v.y+y,v.s+s]));
  }
  const view=Object.freeze({...v,yaw,roll,depth:Object.freeze(depth)});
  return Object.freeze({t:0,views:Object.freeze([view]),points:Object.freeze(points)});
}

function at(frame,variant,t=.2){
  const read=lanes(cfg,variant);
  read(pose(.1),frame);
  return read(pose(t),null);
}

test('upper continuous run supplies a centre support not present as a ray',()=>{
  const f=packet([[26,212],[27,212],[28,212]]);
  assert(!active(at(f,'none')));
  const v=at(f,'full');
  assert(active(v));
  assert.equal(v.part,'head');
  assert(Math.abs(v.source[0])<1e-5);
  assert.equal(v.captured,f.t);
});

test('do not extrapolate through an empty cell, depth jump or a two-cell pair',()=>{
  const pair=packet([[27,212],[28,212]]);
  assert(active(at(pair,'all')));
  assert(!active(at(pair,'full')));
  for(const f of [packet([[25,212],[26,212],[28,212]]),
    packet([[26,212],[27,212],[28,227]])]){
    assert(!active(at(f,'all')));
    assert(!active(at(f,'full')));
  }
});

test('a lateral opening below the crown is not bridged even with three returns',()=>{
  const f=packet([[26,212],[27,212],[28,212]],{pitch:4});
  assert(active(at(f,'all')));
  assert(!active(at(f,'full')));
});

test('a rejected front edge cannot consume the rear collision candidate',()=>{
  const f=packet([[27,170],[44,200]]);
  const single=at(f,'one'),multi=at(f,'full');
  assert(!active(single));
  assert(active(multi));
  assert.equal(multi.part,'chest');
  assert.deepEqual(multi.source,f.points[1]);
  assert.equal(multi.captured,f.t);
});

test('yaw and roll are already in measured points; strong overlapping point is immediate',()=>{
  const f=packet([[28,170]],{yaw:-3,roll:3});
  const v=lanes(cfg)(pose(.1),f);
  assert(active(v));
  assert.equal(v.part,'head');
  assert.deepEqual(v.source,f.points[0]);
});

test('causal packets, body reprojection, bounded hold, and independent published snapshots',()=>{
  const f=packet([[26,212],[27,212],[28,212]]);
  const read=lanes(cfg),trap=t=>({t,get views(){throw Error('invalid payload read')}});
  assert(!active(read(pose(.05),trap(.1))));
  read(pose(.1),f);
  const on=read(pose(.2),trap(0)),copy=structuredClone(on);
  assert(active(on));
  assert(!active(read({...pose(.23),duck:25},null)));
  assert(!active(read(pose(.45),null)));
  assert.deepEqual(on,copy);
  assert.throws(()=>lanes(cfg,'unknown'));
});
