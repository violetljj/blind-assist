import test from 'node:test';
import assert from 'node:assert/strict';
import {spawnSync} from 'node:child_process';
import {fileURLToPath} from 'node:url';
import {compare,createPipeline,THRESHOLD} from './bench.mjs';
import {createToF} from './tof.mjs';
import {rig} from './sense.mjs';
import {reference,VERSION} from './run.mjs';

const cfg={height:176,speed:120,length:1200,res:24,mount:'chest',fov:82,pitch:5,
  delay:100,hold:850,noise:false,seed:17,physics:false,ambient:12,exposure:15,power:100};
const beam={id:'o1',name:'横杆',x:0,y:163,s:145,w:200,h:14,d:10,rho:.5};
const path=n=>Array.from({length:n+1},(_,i)=>({t:i/60,s:i*2,x:0,lean:0,duck:0}));
const near=(actual,expected)=>assert.ok(Math.abs(actual-expected)<1e-8,actual+' ≠ '+expected);

test('15 Hz starts at zero; receive once on the first 60 Hz tick reaching the delay',()=>{
  for(const [delay,steps] of [[0,[0,4,8,12]],[100,[6,10]],[101,[7,11]]]){
    const input=createPipeline({...cfg,delay},[beam]);
    const seen=[];
    for(const [i,pose] of path(12).entries()){
      const {frame,feedback}=input(pose);
      if(frame){
        near(frame.t,seen.length/15);
        assert.ok(frame.points.length);
        seen.push(i);
      }
      if(i<steps[0])assert.deepEqual(feedback.points,[]);
    }
    assert.deepEqual(seen,steps);
  }
});

test('no delivered frame differs from an empty echo; dual views count once',()=>{
  const waiting=compare(cfg,[],path(4));
  assert.equal(waiting.hit,null);
  for(const row of waiting.rows){
    assert.equal(row.frames,0);assert.equal(row.ratio,null);
    assert.equal(row.first,null);assert.equal(row.lead,null);
    assert.equal(row.seconds,0);assert.equal(row.requests,0);
    assert.equal(row.miss,false);
  }
  const clear=compare(cfg,[],path(12));
  assert.equal(clear.rows.length,6);
  for(const row of clear.rows){
    assert.equal(row.frames,2);assert.equal(row.ratio,0);
    assert.equal(row.valid,0);assert.equal(row.requests,0);
  }
  assert.deepEqual(clear.rows[0],{...clear.rows[5],label:'当前方案'});
});

test('all rows stop on the first continuous contact, not the next tick or end of track',()=>{
  const objects=[beam,{...beam,id:'o2',s:220}];
  const poses=path(120),before=structuredClone({cfg,objects,poses});
  const result=compare(cfg,objects,poses);
  assert.deepEqual({cfg,objects,poses},before);
  assert.equal(result.hit.id,'o1');assert.equal(result.hit.part,'head');
  near(result.stop,(145-5-11)/120); // t=1.075, between 60 Hz ticks 64 and 65
  assert.equal(result.duration,2);
  assert.equal(result.threshold,THRESHOLD);
  for(const row of result.rows){
    assert.equal(row.frames,15); // ticks 6...62
    assert.ok(row.seconds>=0&&row.seconds<=result.stop+1e-8);
    assert.equal(row.miss,row.first===null);
    if(row.first===null)assert.equal(row.lead,null);
    else near(row.lead+row.first,result.stop);
  }
  const current=result.rows[0];
  assert.equal(current.requests,1);assert.ok(current.first>=.1);
  near(current.seconds,current.lead); // persisted continuously, fractional last tick
  assert.deepEqual(result.rows,compare(cfg,objects,path(65)).rows);
});

test('an immediate overlap is a miss even if a later frame would trigger',()=>{
  const result=compare(cfg,[{...beam,s:120,d:220}],path(15));
  near(result.stop,0);
  for(const row of result.rows){
    assert.equal(row.frames,0);assert.equal(row.miss,true);
    assert.equal(row.first,null);assert.equal(row.lead,null);
  }
});

test('physical profiles share the path and seed, geometric controls disable noise',()=>{
  const input={...cfg,mount:'dual',res:8,physics:true,noise:true};
  const a=compare(input,[beam],path(20)),b=compare(input,[beam],path(20));
  assert.deepEqual(a,b);
  assert.deepEqual(a.rows[0],{...a.rows[3],label:'当前方案'});
  assert.deepEqual(a.rows.map(r=>r.physics),[true,true,true,true,false,false]);
  assert.deepEqual(a.rows.map(r=>r.noise),[true,true,true,true,false,false]);
  assert.deepEqual(a.rows.map(r=>r.res),[8,8,8,8,8,24]);
});

test('a 40 ms exposure uses three past midpoints, never the next pose',()=>{
  const input={...cfg,res:8,physics:true,delay:0,exposure:40};
  const receive=createPipeline(input,[beam]);
  const control=createToF(input,[beam],rig);
  const poses=path(4);
  const first=receive(poses[0]).frame;
  assert.deepEqual(first.views[0].depth,control(poses[0],0).views[0].depth);
  for(const pose of poses.slice(1,4))receive(pose);
  const last=poses[4],actual=receive(last).frame;
  const samples=[2,2.8,3.6].map(i=>({...last,t:i/60,s:i*2}));
  const expected=control(last,1,samples);
  assert.ok(actual.points.length);
  assert.deepEqual(actual.views[0].depth,expected.views[0].depth);
  assert.notDeepEqual(actual.views[0].depth,control(last,1).views[0].depth);
});

test('CLI validates playback and ignores supplied scores',()=>{
  const cli=fileURLToPath(new URL('./bench-cli.mjs',import.meta.url));
  const objects=[beam],poses=reference(cfg).slice(0,21);
  const run=version=>spawnSync(process.execPath,[cli,'-'],{
    input:JSON.stringify({version,cfg,objects,poses,hit:{t:0},rows:[]}),
    encoding:'utf8',windowsHide:true
  });
  const good=run(VERSION);
  assert.equal(good.status,0,good.stderr);
  assert.deepEqual(JSON.parse(good.stdout),compare(cfg,objects,poses));
  const bad=run('unknown');
  assert.equal(bad.status,1);
  assert.equal(bad.stdout,'');
});
