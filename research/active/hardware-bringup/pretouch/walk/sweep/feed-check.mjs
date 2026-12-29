// Check the minimal receiver independently from the replay adapter. Only
// known calibration and 64-zone packets + measured angles cross the boundary.
import {join} from 'node:path';
import {isDeepStrictEqual as equal} from 'node:util';
import {open,read} from './pool.mjs';
import {context} from './run.mjs';
import {course} from './stream.mjs';
import {disturbed} from './body-imu.mjs';
import {primary,wearable as design} from './choices.mjs';
import {receiver} from './wearable.mjs';
import {predictor} from './online.mjs';
import {fastPoint} from './ribbon.mjs';
import {replay} from './evaluate.mjs';
import {worldPolicies} from './blind-body.mjs';
import {score} from '../occupancy/harness.mjs';
import {agreement,deltaCounts} from './precision.mjs';

import {panelFrames,skewDegrees} from './panel.mjs';

const skewHalf=primary.replace('body/','bodyCrooked50/');
export function minimal(item,check=false,fixture=false){
  const {scene,record}=item;
  const {poses,calibration,boxes,hit,stop}=course(scene);
  const head=!!record.profile.head;
  const config={height:calibration.height,mount:head?'forehead':'chest'};
  const measured=disturbed(scene,record);
  const mode=fixture?skewHalf:primary;
  if(fixture){
    const {actual,imu}=record.frames[0],{wearSeed}=record.unit;
    const samples=panelFrames(actual,wearSeed^0x4bddfe3,skewDegrees(wearSeed));
    config.board={pitch:imu.pitch,roll:imu.roll,yaw:imu.yaw,weight:.5,
      depths:samples.map(f=>f.depth)};
  }
  const stream=receiver(config);
  const ref=check?replay(scene,record,mode):null;
  const ticks=[],origins=new Map();
  let cursor=0;
  for(const [i,truth] of poses.entries()){
    const now=truth.t,raw=record.frames[cursor]?.raw;
    let packet=null;
    if(raw&&raw.t+.033<=now+1e-8){
      const {pitch,yaw,roll}=measured[cursor++];
      packet={pitch,yaw,roll,t:raw.t,depth:raw.depth};
    }
    const {p,f,health}=stream.tick(now,packet);
    if(health==='gap')throw Error('Unexpected gap');
    if(check&&(!equal(p,ref.ticks[i].p)||!equal(f,ref.ticks[i].f)))
      throw Error('Different input at '+[scene.id,record.unit.kind,i].join('/'));
    ticks.push({p,f});
    // Only the judge uses these after the online decisions are irrevocable.
    origins.set(now,[truth.x+(head?truth.lean:0),-truth.duck,truth.s-p.s]);
  }
  return {scene,unit:{...record.unit,mode},calibration:stream.cfg,
    boxes,hit,stop,ticks,origins};
}

export function verifyStream(root,stage='field',limit=Infinity,fixture=false){
  if(!['field','head'].includes(stage)||fixture&&stage!=='field')throw Error('Expected field or head');
  const source=join(root,'records',stage),folder=join(root,'results',stage,fixture?'fixture':'deploy');
  const raw=open(source),result=open(folder);
  if(result.manifest.meta.source!==raw.run.digest)throw Error('Wrong source');
  const {branches}=context(root,{...design([primary]),branches:design([primary]).branches.slice(1,2)});
  const rules={p1:fastPoint,R:cfg=>predictor(cfg),liveD:cfg=>predictor(cfg,branches[0].model)};
  if(fixture)delete rules.p1;
  const peakDrift=deltaCounts();
  let trials=0,ticks=0,frames=0,scores=0;
  for(let i=0;i<raw.run.count;i++){
    const input=read(source,i),saved=read(folder,i);
    for(const [j,item] of input.entries()){
      const obs=minimal(item,true,fixture);
      const out=score(obs,worldPolicies(obs,rules));
      const frozen=saved[j].filter(r=>r.mode===obs.unit.mode&&Object.hasOwn(rules,r.name));
      if(!agreement(out,frozen,peakDrift))throw Error('Different scores at '+stage+'/'+i+'/'+j);
      ticks+=obs.ticks.length;frames+=out[0].frames;scores+=out.length;trials++;
      if(trials>=limit)break;
    }
    if(trials>=limit)break;
  }
  if(trials!==Math.min(limit,raw.manifest.meta.trials))throw Error('Insufficient coverage');
  return {stage,digest:result.run.digest,trials,ticks,frames,scores,peakDrift,methods:Object.keys(rules)};
}

if(import.meta.main){
  const [root,stage,n]=process.argv.slice(2);
  const fixture=n==='fixture';
  console.log(JSON.stringify(verifyStream(root,stage,n===undefined||fixture?Infinity:Number(n),fixture)));
}
