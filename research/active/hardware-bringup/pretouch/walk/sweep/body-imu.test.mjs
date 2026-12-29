import test from 'node:test';
import assert from 'node:assert/strict';
import {course} from './stream.mjs';
import {inertialTrack,motion,sampleIMU} from './imu.mjs';
import {shift} from './shift.mjs';
import {bodySpecific,disturbed} from './body-imu.mjs';

const unit={kind:'walk',wearSeed:6151,offset:2};
const close=(x,y)=>assert.ok(Math.abs(x-y)<1e-8,`${x} vs ${y}`);

// Only pose and timestamp fixtures; no optical simulation or study recordings.
function fixture(path,objects=[]){
  const scene={spec:{scene:objects,motion:path,cfg:{speed:100}}};
  const {poses,cfg,hit}=course(scene);
  const frames=poses.filter((p,i)=>i%4===0&&p.t+cfg.delay/1000<=poses.at(-1).t+1e-8)
    .map(({t})=>({raw:{t}}));
  return {scene,poses,hit,record:{unit,frames}};
}
function toWorld({pitch,roll,yaw},[x,y,s]){
  const p=pitch*Math.PI/180,r=roll*Math.PI/180,w=yaw*Math.PI/180;
  const right=x*Math.cos(r)-y*Math.sin(r),level=y*Math.cos(r)+x*Math.sin(r);
  const forward=s*Math.cos(p)-level*Math.sin(p),up=level*Math.cos(p)+s*Math.sin(p);
  return [right*Math.cos(w)+forward*Math.sin(w),up,forward*Math.cos(w)-right*Math.sin(w)];
}

test('straight and head-only movements exactly reproduce both original IMU and shift',()=>{
  for(const path of ['straight',[{s:35,lean:-10},{s:110,lean:6}]]){
    const {scene,record}=fixture(path);
    for(const kind of ['static','walk','rough']){
      const args=[kind,unit.wearSeed,unit.offset];
      const angle=motion(...args).read,original=shift(sampleIMU(inertialTrack(...args).ideal,unit.wearSeed));
      const out=disturbed(scene,{unit:{...unit,kind},frames:record.frames});
      for(const [i,{raw:{t}}] of record.frames.entries()){
        const {pitch,roll,yaw}=out[i];
        assert.deepEqual({pitch,roll,yaw},angle(t));
        assert.deepEqual(out[i],original(t));
      }
    }
  }
});

test('local force projects back to +x, -duck; no gyro change, pre-echo or artificial end brake',()=>{
  const track=inertialTrack('rough',77,-2);
  const poses=[{t:0,x:0,duck:0},{t:.5,x:0,duck:0},{t:.7,x:12,duck:8},{t:.9,x:24,duck:16}];
  const sample=bodySpecific(poses,track);
  for(const t of [-1,0,.49,.5,.85,.91,1.05])assert.deepEqual(sample(t),track.ideal(t));
  const integral=[0,0,0];
  for(let k=0;k<300;k++){
    const t=.5+k/1000,a=sample(t),b=track.ideal(t);
    assert.deepEqual(a.slice(3),b.slice(3));
    const world=toWorld(track.at(t),a.map((v,i)=>(v-b[i])*980.665));
    const weight=(1-Math.cos(2*Math.PI*k/300))/.30;
    close(world[0],60*weight);close(world[1],-40*weight);close(world[2],0);
    for(let i=0;i<3;i++)integral[i]+=world[i]/1000;
  }
  close(integral[0],60);close(integral[1],-40);
});

test('original first-contact cutoff, no gaps, no post-contact extension',()=>{
  const target={id:'target',name:'bar',x:0,y:160,s:160,w:80,h:40,d:8};
  const {scene,hit,record}=fixture([{s:40,x:10}],[target]);
  assert.ok(hit);
  assert.equal(disturbed(scene,record).length,record.frames.length);
  assert.throws(()=>disturbed(scene,{unit,frames:record.frames.slice(1)}),/continuous/);
  assert.throws(()=>disturbed(scene,{unit,frames:[...record.frames,{raw:{t:hit.t}}]}),/cutoff/);
});

test('small active-motion sensitivity fixture, same calibration and no future signal',t=>{
  const path=[{s:60,x:18},{s:135,duck:16},{s:195,x:-5},{s:250,duck:0}];
  const {scene,poses,record}=fixture(path);
  const track=inertialTrack(unit.kind,unit.wearSeed,unit.offset);
  const times=record.frames.map(f=>f.raw.t);
  const active=disturbed(scene,record);
  const metrics=[];
  for(const width of [0,.15,.30,.45]){
    const ideal=width?bodySpecific(poses,track,width):track.ideal;
    const read=shift(sampleIMU(ideal,unit.wearSeed));
    let r=0,d=0,late=0,nLate=0;
    for(const [i,time] of times.entries()){
      const out=read(time),actual=track.at(time);
      if(width===.30||time<=.60)assert.deepEqual(out,active[i]);
      r+=(out.roll-actual.roll)**2;
      const error=(out.dx-actual.dx)**2+(out.dy-actual.dy)**2+(out.ds-actual.ds)**2;
      d+=error;
      if(time>2.2){late+=error;nLate++}
    }
    metrics.push({width,roll:Math.sqrt(r/times.length),position:Math.sqrt(d/times.length),
      afterWarmup:Math.sqrt(late/nLate)});
  }
  t.diagnostic('n='+times.length+' RMSE deg / cm: '+JSON.stringify(metrics));
  assert.ok(metrics[2].position>metrics[0].position);
  assert.ok(metrics[2].afterWarmup>metrics[0].afterWarmup);
});
