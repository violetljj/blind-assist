/** Post-run checks on the saved grid only. No new simulation or tuning. */
import {readFileSync} from 'node:fs';
import assert from 'node:assert/strict';
import {suite,VERSION,TARGET} from './lab.mjs';
import {knots} from './model.mjs';

const rows=readFileSync(process.argv[2],'utf8').trim().split(/\r?\n/).map(line=>JSON.parse(line));
const grid=Array.from(suite());
assert.equal(rows.length,grid.length);
const fast=new Map(),transitions={fixed:{},late:{}};
for(const [i,r] of rows.entries()){
  assert.equal(r.id,i+1);
  assert.equal(r.version,VERSION);
  assert.deepEqual(r.config,grid[i]);
  const {motion,speed,shift,...params}=r.config;
  const tally=transitions[motion],key=r.results.B.outcome+'->'+r.results.C.outcome;
  tally[key]=(tally[key]??0)+1;
  if(motion!=='late')continue;
  const a=rows[i-1];
  assert.deepEqual({...a.config,motion},r.config);
  assert.equal(a.hits.length,r.hits.length);
  for(const [j,h] of r.hits.entries()){
    assert.equal(h.part,a.hits[j].part);
    assert.ok(Math.abs(h.time-a.hits[j].time)<1e-7);
  }
  for(const k of ['A','B']){
    assert.equal(a.results[k].outcome,r.results[k].outcome);
    assert.equal(a.results[k].first,r.results[k].first);
  }
  if(speed===140){
    const id=JSON.stringify(params);
    if(!fast.has(id))fast.set(id,[]);
    fast.get(id).push(r);
  }
}
// All three head trajectories are centered before move. The external scene,
// mounting, speed, sampling mode and noise seed are identical within each group.
// If a contact deadline precedes move, an online policy has no change to observe.
let mixed=0,hits=0,clear=0;
for(const group of fast.values()){
  assert.deepEqual(group.map(r=>r.config.shift),[-8,0,8]);
  const contacts=group.filter(r=>r.hit);
  if(!contacts.length||contacts.length===group.length)continue;
  const move=knots(group[0].config)[1][0];
  for(const r of contacts)assert.ok(r.hit.time-TARGET<move);
  mixed++;hits+=contacts.length;clear+=group.length-contacts.length;
}
console.log(JSON.stringify({pairs:rows.length/2,transitions,fastLate:{groups:fast.size,mixed,hits,clear}},null,2));
