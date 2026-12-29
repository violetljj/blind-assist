import test from 'node:test';
import assert from 'node:assert/strict';
import {volume} from './volume.mjs';

const cfg={speed:120,height:176,res:8,hold:850,fov:45,pitch:0,mount:'chest',delay:100};
const pose=t=>({x:0,s:12,lean:0,duck:0,t:t+.1});
const pressure=r=>Math.max(r.left,r.right);

// Look at a fixed front plane 100 cm ahead of the optical aperture.
// Vary the valid zone mask while preserving the exact calibration.
function packet(t,cols,d=100,x=0){
  const points=[],depth=new Float32Array(64),step=Math.tan(Math.PI/8)/4;
  for(const i of cols){
    depth[8+i]=d;
    points.push(Object.freeze([x+(i-3.5)*step*d,135+2.5*step*d,16+d]));
  }
  const camera=Object.freeze({cols:8,rows:8,x,y:135,s:16,pitch:0,fov:45,depth,
    get zones(){throw Error('histogram not available')}});
  return Object.freeze({t,views:[camera],points:Object.freeze(points)});
}

test('volume: a single return is useful; repeat support grows without backdating',()=>{
  const observe=volume(cfg),peak=volume(cfg,'flat');
  const packet0=packet(0,[4]);
  const r=observe(pose(0),packet0),first=structuredClone(r);
  assert.deepEqual(r,peak(pose(0),packet0));
  assert.ok(pressure(r)>=.45);
  assert.equal(r.captured,0);
  assert.equal(r.part,'head');
  assert.equal(r.source[2],116);
  const next=packet(1/15,[4]);
  const changed=observe(pose(next.t),next);
  assert.ok(pressure(changed)>pressure(peak(pose(next.t),next)));
  assert.equal(changed.captured,next.t);
  assert.deepEqual(r,first);
});

test('volume: corroborated boundary moves, isolated blank frames merely age the hit',()=>{
  const run=(variant,cols)=>{
    const receive=volume(cfg,variant);
    receive(pose(0),packet(0,[4]));
    let out;
    for(let tick=1;tick<=3;tick++)out=receive(pose(tick/15),packet(tick/15,cols));
    return out;
  };
  assert.ok(pressure(run('full',[5]))<.45);
  assert.ok(pressure(run('flat',[5]))>=.45);
  const hold=run('full',[]);
  assert.ok(pressure(hold)>=.45);
  assert.equal(hold.captured,0);
});

test('volume: never fabricates a bridge through a two-zone hole',()=>{
  for(const variant of ['full','flat']){
    const receive=volume(cfg,variant);
    for(let tick=0;tick<10;tick++){
      const frame=packet(tick/15,[1,2,5,6]);
      assert.ok(pressure(receive(pose(frame.t),frame))<.45);
    }
  }
});

test('volume: update sweep on pose changes, not just on delivery; eventually forget',()=>{
  const receive=volume(cfg);
  assert.ok(pressure(receive(pose(0),packet(0,[3,4])))>=.45);
  assert.equal(pressure(receive({...pose(.1),duck:30},null)),0);
  assert.ok(pressure(receive(pose(.2),null))>=.45);
  const stale=receive(pose(2),null);
  assert.equal(pressure(stale),0);
  assert.equal(stale.source,null);
  assert.equal(stale.captured,null);
});

test('volume: duplicate and future packets do not change evidence',()=>{
  for(const variant of ['full','flat']){
    const receive=volume(cfg,variant);
    const before=receive(pose(0),packet(0,[3]));
    for(const t of [0,1,-.3]){
      const invalid={t,get points(){throw Error('invalid')},get views(){throw Error('invalid')}};
      assert.deepEqual(receive(pose(.02),invalid),before);
    }
  }
});

test('volume: sparse return near envelope can fire before confirmation, for one frame only',()=>{
  const receive=volume(cfg);
  // Zone centre at +11.15 cm; its centre is just beyond the head.
  const offset=11.15-.5*Math.tan(Math.PI/8)*75/4;
  const impulse=receive(pose(0),packet(0,[4],75,offset));
  assert.ok(Math.abs(impulse.source[0]-11.15)<1e-8);
  assert.ok(pressure(impulse)>=.45);
  assert.ok(pressure(receive(pose(1/15),packet(1/15,[])))<.45);
});

test('volume: mirror a moving frame of reference with its calibrated lens',()=>{
  const observe=volume(cfg),mirror=volume(cfg);
  for(let i=0;i<7;i++){
    const t=i/15,d=129-i*4,x=1.3+i*.3;
    const a=observe({...pose(t),x},packet(t,[4],d,x));
    const b=mirror({...pose(t),x:-x},packet(t,[3],d,-x));
    assert.ok(Math.abs(a.left-b.right)<1e-7);
    assert.ok(Math.abs(a.right-b.left)<1e-7);
  }
});
