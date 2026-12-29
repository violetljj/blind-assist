// Local CPU smoke test. Time only the calibrated tick, not JSON, sensor,
// rasterization, marker extraction, rendering or storage.
import assert from 'node:assert/strict';
import {performance} from 'node:perf_hooks';
import {cpus} from 'node:os';
import {join} from 'node:path';
import {read,open} from '../sweep/pool.mjs';
import {loadModel} from './scores.mjs';
import {course} from './wires.mjs';
import {session} from './instrument.mjs';
import {stream} from './example.mjs';

function summarize(values){
  values.sort((x,y)=>x-y);
  const p=f=>values[Math.floor((values.length-1)*f)];
  return {n:values.length,mean:values.reduce((s,x)=>s+x,0)/values.length,
    median:p(.5),p95:p(.95),p99:p(.99)};
}
function checkOne(row,i,light,target,model,stats){
  const snapshots=stream(row,i,light),step=session(model);
  const round=x=>JSON.parse(JSON.stringify(x));
  step(round(snapshots.next().value));
  const track=course(row.scenes[i]),labels=light?[light+'Fade',light+'Fade~plus']:['D','trim.centre'];
  const expected=labels.map(k=>target[k]);
  const observed=expected.map(()=>({first:null,seconds:0,bursts:0,on:false}));
  let ticks=0;
  for(const item of snapshots){
    const packet=round(item);
    const a=performance.now(),r=step(packet),cost=(performance.now()-a)*1000;
    const p=track.poses[ticks++];
    const end=track.poses[ticks]?.t??track.stop;
    assert.equal(r.t,p.t);
    assert.notEqual(r.health,'gap');
    if(Math.max(r.base.left,r.base.right)>=.45)assert.equal(r.base,r.answer);
    if(stats)stats[light?(item.tof?'bothInputs':'withCamera'):(item.tof?'depth':'clock')].push(cost);
    for(const [k,v] of [r.base,r.answer].entries()){
      const x=observed[k],active=Math.max(v.left,v.right)>=.45;
      if(active){
        assert.ok(v.captured+.066<=p.t+1e-8);
        x.first??=p.t;
        x.seconds+=end-p.t;
        if(!x.on)x.bursts++;
      }
      x.on=active;
    }
  }
  for(const [k,x] of observed.entries()){
    for(const field of ['first','seconds','bursts'])assert.equal(x[field],expected[k][field]);
  }
  return ticks;
}
export function verifyInstrument(root){
  const key='main-all-far.arc.tile',records=join(root,'records',key);
  const cache=join(root,'transport',key),vision=join(root,'dropouts');
  const {manifest}=open(vision,false);
  const {size}=open(records,false).manifest.meta;
  const model=loadModel(join(root,'..','sweep-20261230'));
  const stats={depth:[],clock:[],bothInputs:[],withCamera:[]};
  let trips=0,checks=0;
  const select=[4,9,2,12,19,23,38,47,60,68,75,84,91,105,121,139,158,178,184,187,200];
  for(const [j,b] of select.entries()){
    const group=read(records,b),answers=read(cache,b);
    for(let k=0;k<size;k++){
      const row=group[k];
      for(let i=0;i<row.scenes.length;i++){
        checks+=checkOne(row,i,null,answers[k][i].views.fastTrim.alarms,model,j?stats:null);
        trips++;
      }
    }
  }
  for(const b of [0,12,20,32]){
    const group=read(records,b+manifest.meta.first),answers=read(vision,b);
    for(let k=0;k<6;k++)for(const i of [0,1]){
      checks+=checkOne(group[k],i,['room','mixed','backlit'][k%3],
        answers[k][i].views.trim.alarms,model,stats);
      trips++;
    }
  }
  return {cpu:cpus()[0].model,version:process.version,trips,checks,
    us:Object.fromEntries(Object.entries(stats).map(([k,v])=>[k,summarize(v)]))};
}

if(import.meta.main)console.log(JSON.stringify(verifyInstrument(process.argv[2])));
