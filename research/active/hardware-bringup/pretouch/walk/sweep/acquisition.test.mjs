import {test} from 'node:test';
import assert from 'node:assert/strict';
import {fresh} from '../occupancy/fresh.mjs';
import {capture,replay,course} from './stream.mjs';
import {profiles,timeOverride} from './acquisition.mjs';
import {exposure} from './visibility.mjs';
import {inertialTrack} from './imu.mjs';
import {createOptical} from './optical.mjs';

const scene=fresh[17];
const u={id:scene.id,kind:'rough',offset:-2,ambient:4,seed:1234,wearSeed:4321};
test('complete optical tail allows shorter latency, old data are not padded',()=>{
  const a=capture(scene,u,true),b=capture(scene,u,true,{sub:4});
  assert.deepEqual(b.frames.slice(0,a.frames.length),a.frames);
  const old=replay(scene,a,'imu').ticks;
  assert.deepEqual(replay(scene,b,'imu').ticks,old);
  const next=replay(scene,timeOverride(b,33),'imu').ticks;
  const count=ticks=>ticks.filter(t=>t.f).length;
  assert.ok(count(next)>count(old));
  assert.ok(next.filter(t=>t.f).every(({p,f})=>Math.abs(p.t-f.t-2/60)<1e-8));
  assert.throws(()=>timeOverride(a,33),/tail/);
});

test('independent per-slot timing reconstructs the original raw packet and both peaks',()=>{
  const track=course(scene),wear=inertialTrack(u.kind,u.wearSeed,u.offset);
  for(const profile of [profiles.short,profiles.four,profiles.bands]){
    const r=capture(scene,u,true,profile);
    const sensor=createOptical({...track.cfg,...profile,ambient:u.ambient,seed:u.seed,
      dual:true,quality:true},track.boxes);
    for(const i of [0,1,3,6,10,16]){
      const {actual,raw}=r.frames[i];
      assert.deepEqual(sensor(actual,i,exposure(track,wear,i,profile)),raw);
    }
  }
  assert.throws(()=>capture(scene,u,true,{...profiles.four,exposure:17}),/Overlapping/);
});
