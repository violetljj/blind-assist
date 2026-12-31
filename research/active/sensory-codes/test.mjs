import test from 'node:test';
import assert from 'node:assert/strict';
import {act,grid,bodies,sample,poses,probes,encoder,play,readAt,reward} from './world.mjs';
import {laboratory,evolve} from './learn.mjs';
import {weigh} from './run.mjs';

test('positive clearances required and poses feasible',()=>{
  assert.equal(reward([5,175,54],bodies[0],[0,0]),0);
  assert.equal(reward([0,170,54],bodies[0],[0,0]),0);
  assert.equal(reward([5,170,54],bodies[0],[4,4]),92);
  assert.equal(grid().length,693);
  for(const d of [...grid(),...sample(2,100,true)])for(const b of bodies){
    assert.ok(poses.some(p=>reward(d,b,p)>0));
  }
});

test('the only channel is a pair of two-bit symbols',()=>{
  for(const invalid of [-1,4,1.01,NaN]) assert.throws(()=>readAt(()=>invalid,[1,170,54],0));
  const inputs=[],user={ask:[1,2,3,4],pose:Array.from({length:16},(_,i)=>i)};
  const packet=(...args)=>{inputs.push(args);return inputs.length===1?2:1};
  const trial=play(packet,user,[3,169,60]);
  assert.deepEqual(inputs,[[27,33,-1],[17,43,-1]]);
  assert.deepEqual(trial,{a:2,k:3,b:1,id:9});
  assert.equal(act(user,1,2),6);
});

test('exhaustive conditional policy agrees with a direct enumeration',()=>{
  const doors=sample(99,17),body=bodies[0],fit=laboratory(doors,[body]);
  const d={kind:'axes',p:[-2,3]},send=encoder(d);
  const gain=(ds,k)=>[0,1,2,3].reduce((s,y)=>{
    const rows=ds.filter(door=>readAt(send,door,k)===y);
    return s+Math.max(...poses.map(pose=>rows.reduce((v,door)=>v+reward(door,body,pose),0)));
  },0);
  const expected={
    one:gain(doors,0),
    fixed:Math.max(...probes.map((_,k)=>[0,1,2,3].reduce((s,x)=>
      s+gain(doors.filter(door=>readAt(send,door,0)===x),k),0))),
    active:[0,1,2,3].reduce((s,x)=>s+Math.max(...probes.map((_,k)=>
      gain(doors.filter(door=>readAt(send,door,0)===x),k))),0)
  };
  for(const mode of Object.keys(expected)){
    const u=fit(d,mode).users[0];
    assert.equal(u.value,expected[mode]);
    assert.equal(u.value,doors.reduce((s,door)=>s+reward(door,body,poses[play(send,u,door).id]),0));
  }
});

test('seed reproducibility, monotone search, same initial observations',()=>{
  const fit=laboratory(sample(123,70),bodies);
  const a=evolve(fit,333,4,7);
  assert.deepEqual(a,evolve(fit,333,4,7));
  assert.ok(a.curve.every((s,i,v)=>!i||v[i-1]<=s));
  const send=encoder(a.design),door=[3,174,67];
  assert.equal(play(send,a.users[0],door).a,play(send,a.users[1],door).a);
  assert.equal(readAt(send,door,0),readAt(send,[13,182,67],14));
});

test('independent bit flips alter the next probe and preserve probability mass',()=>{
  const u={ask:[0,1,2,3],pose:Array(16).fill(1)};
  u.pose[0]=0;
  const door=[0,180,50];
  const {pass,score}=weigh(()=>0,[u],[door],[bodies[0]],{noise:.05});
  assert.ok(Math.abs(pass-.95**4)<1e-10);
  assert.ok(Math.abs(score-100*.95**4)<1e-10);
  const seen=[];
  play((...q)=>{seen.push(q);return 0},u,door,8);
  assert.deepEqual(seen[1],[30,20,10]);
});

test('unseen pairs back off even for a repeated center probe',()=>{
  const ds=grid(),fit=laboratory(ds,bodies);
  const cold=fit({kind:'none',p:[]}).users;
  for(const u of cold)assert.equal(new Set(u.pose).size,1);
  const model=fit({kind:'bands',p:[6]},'one');
  const u=model.users[0];
  let calls=0;
  const q=play(()=>{calls++;return 2},u,ds[0],3);
  assert.equal(calls,1);
  assert.equal(q.b,q.a);
  const v=weigh(()=>0,cold,ds,bodies,{noise:.05});
  assert.ok(Math.abs(v.score-fit({kind:'none',p:[]}).train)<1e-8);
});
