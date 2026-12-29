import test from 'node:test';
import assert from 'node:assert/strict';
import {patch} from './patch.mjs';
import {rig} from '../sense.mjs';

const cfg={height:176,speed:120,pitch:6,hold:850,delay:100,mount:'chest',res:8,fov:45};
const pose=t=>({t,s:t*cfg.speed,x:0,lean:0,duck:0});
const on=v=>Math.max(v.left,v.right)>=.45;

// Use actual zone centres and pose at capture, but prescribe a depth packet.
function packet(t,returns,c=cfg){
  const [v]=rig(c,pose(t)),depth=new Float32Array(64),points=[];
  const angle=c.pitch*Math.PI/180,step=Math.tan(Math.PI/8)/4;
  const cs=Math.cos(angle),sn=Math.sin(angle);
  for(const [k,d] of returns){
    const x=(k%8-3.5)*step,y=(3.5-Math.floor(k/8))*step;
    depth[k]=d;
    points.push(Object.freeze([v.x+x*d,v.y+(cs*y+sn)*d,v.s+(cs-sn*y)*d]));
  }
  return {t,points,views:[{...v,depth}]};
}

const slab=()=>packet(0,[[27,196],[28,196]]);

test('two just-missing centre rays can jointly support a real overhead contact',()=>{
  const full=patch(cfg),points=patch(cfg,'points'),f=slab();
  for(const read of [full,points])assert(!on(read(pose(.1),f)));
  const v=full(pose(.75),null);
  assert(on(v));
  assert.equal(v.captured,0);
  assert.equal(v.part,'head');
  assert(Math.abs(v.source[0])<1e-6);
  assert.equal(v.source[2],f.points[0][2]);
  assert(!on(points(pose(.75),null)));
});

test('missing cells, a depth step, diagonals and row wrap are not bridges',()=>{
  for(const [pitch,returns] of [
    [6,[[26,196],[29,196]]],
    [6,[[27,196],[28,215]]],
    [1,[[19,196],[28,196]]],
    [1,[[23,196],[24,196]]]
  ]){
    const c={...cfg,pitch},read=patch(c);
    read(pose(.1),packet(0,returns,c));
    assert(!on(read(pose(.85),null)));
  }
});

test('a packet gap need not remove an occupied patch; expiry still works',()=>{
  const read=patch(cfg);
  read(pose(.1),slab());
  const before=read(pose(.75),packet(.65,[])),copy=structuredClone(before);
  assert(on(before));
  assert.equal(before.captured,0);
  const after=read(pose(1.1),null);
  assert.deepEqual(after,{left:0,right:0,part:null,source:null,captured:null});
  assert.deepEqual(before,copy);
});

test('a held patch is reprojected when the body ducks',()=>{
  const read=patch(cfg);
  read(pose(.1),slab());
  assert(on(read(pose(.75),null)));
  assert(!on(read({...pose(.78),duck:20},null)));
});

test('future/repeated packets cannot renew a measurement',()=>{
  const read=patch(cfg),trap=t=>({t,get views(){throw Error('unexpected packet access')}});
  assert(!on(read(pose(.1),trap(.2))));
  read(pose(.2),slab());
  assert(on(read(pose(.75),trap(0))));
  assert(!on(read(pose(1.1),trap(0))));
  assert.throws(()=>patch(cfg,'unknown'));
});

test('five newer same-depth contacts can supersede an old bridge before expiry',()=>{
  const read=patch(cfg);
  read(pose(.1),slab());
  for(let i=0;i<5;i++){
    const t=.425+i/15;
    // A revised narrow return at the left of the head rather than across it.
    read(pose(t+.1),packet(t,[[26,196-t*cfg.speed]]));
    if(i===3)assert(on(read(pose(.74),null)));
  }
  assert(!on(read(pose(.81),null)));
});
