import {test} from 'node:test';
import assert from 'node:assert/strict';
import {createPlayer} from './player.mjs';
import {courses} from './course.mjs';
import {defaults,reference,validateRun} from './run.mjs';

const cfg={...defaults,physics:false,noise:true};
const objects=courses[0].objects;
const straight=reference(cfg);

test('seek reuses cached deliveries and never displays a future frame',()=>{
  const player=createPlayer(cfg,objects,straight);
  assert.equal(player.current.frame,null);
  assert.equal(player.seek(5).frame,null);
  const frame=player.advance().frame;
  assert.equal(frame.t,0);
  assert.equal(player.seek(9).frame,frame);
  assert.notEqual(player.seek(10).frame,frame);
  const after=player.seek(200);
  assert.equal(player.seek(-8).index,0);
  assert.equal(player.seek(6).frame,frame);
  assert.equal(player.seek(200).feedback,after.feedback);
  assert.equal(player.seek(99999).pose.s,1200);
  assert.equal(player.advance({x:80}).index,straight.length-1);
  assert.equal(player.hit,player.events[0]);
  assert.equal(player.events.length,6);
  const tick=player.history.findIndex(h=>h.hit);
  assert.equal(player.seek(tick).contacts[0],player.hit);
  assert.equal(player.current.hit,player.hit);
  assert.equal(player.seek(tick-1).hit,null);
});

test('branching erases only the future and preserves ongoing contact state',()=>{
  const player=createPlayer(cfg,objects,straight);
  const first=player.hit;
  player.seek(142); // still intersecting the introductory bar
  player.branch();
  assert.equal(player.poses.length,143);
  assert.equal(player.history.length,143);
  assert.deepEqual(player.events,[first]);
  assert.equal(straight.length,656);
  for(let i=0;i<90;i++)player.advance({x:45,lean:-13,duck:15});
  assert.equal(player.poses.length,233);
  assert.deepEqual(player.events,[first]);
  assert.deepEqual(validateRun(player.run),player.run);
  player.seek(0);
  player.advance({x:-58});
  assert.equal(player.history.length,2);
  assert.equal(player.events.length,0);
  assert.equal(player.hit,null);
  assert.equal(player.current.frame,null);
  assert.ok(player.current.pose.x<0);
});

test('live takeover matches full replay, including delayed noisy dToF and exposure history',()=>{
  const c={...defaults,speed:180,exposure:40,mount:'dual',delay:500,hold:1800};
  const initial=reference(c,true).slice(0,225);
  const player=createPlayer(c,objects,initial);
  player.seek(192);
  for(let i=0;i<48;i++)player.advance({duck:0,x:-40,lean:8});
  const replay=createPlayer(c,objects,player.poses);
  assert.deepEqual(player.history,replay.history);
  assert.deepEqual(player.events,replay.events);
  for(const i of [0,192,193,202,225,240]){
    const a=player.seek(i),b=replay.seek(i);
    assert.deepEqual(a.frame,b.frame);
    assert.deepEqual(a.feedback,b.feedback);
    assert.deepEqual(a.rig,b.rig);
  }
});

test('comparison cache tracks path changes, not cursor motion',()=>{
  const player=createPlayer(cfg,objects,straight.slice(0,8));
  const report=player.report();
  player.seek(2);
  assert.equal(player.report(),report);
  player.advance({x:20});
  const changed=player.report();
  assert.notEqual(changed,report);
  assert.equal(changed.duration,player.current.pose.t);
  assert.equal(changed.rows.length,6);
});
