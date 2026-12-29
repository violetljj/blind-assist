// Counterfactual *body only*. Without moving the sensor or obstacles, can
// the same input prefix also come from a walk with no collision? No redraw.
import {isDeepStrictEqual as equal} from 'node:util';
import {join} from 'node:path';
import {VERSION,prepare} from '../engine.mjs';
import {step} from '../course.mjs';
import {logPath} from '../run.mjs';
import {course} from './stream.mjs';
import {replay} from './evaluate.mjs';
import {exposure} from './visibility.mjs';
import {primary} from './choices.mjs';
import {open,read} from './pool.mjs';

function candidate(poses,cfg,offset,forehead){
  const out=[poses[0]];
  for(const original of poses.slice(1)){
    const prev=out.at(-1);
    const lean=prev.s<35?0:offset;
    const p=step(prev,{...original,lean},cfg);
    if(forehead)p.x=-p.lean||0; // straight original only; normalise -0 for strict replay
    if(p.s!==original.s||p.t!==original.t||p.duck!==original.duck||
       (forehead?p.x+p.lean!==original.x+original.lean:p.x!==original.x))
      throw Error('Changed anchor');
    out.push(p);
  }
  return out;
}

// For a chest anchor compare 'no lean at all' first, then two fixed offsets.
// For a forehead anchor, only use initially straight routes without any
// lean or lateral component, so torso and head offsets cancel exactly.
export function counterfactual(scene,forehead=false){
  const track=course(scene);
  if(!scene.positive||!track.hit)return null;
  if(forehead){
    if(!['left','right'].includes(track.hit.part)||scene.spec.motion!=='straight')return null;
  }else if(track.hit.part!=='head')return null;
  const {cfg,objects,poses}=prepare(scene.spec);
  const path=poses.filter(p=>p.s<=400+1e-8);
  for(const offset of forehead?[-6,6]:[0,-6,6]){
    const poses=candidate(path,cfg,offset,forehead);
    // Validate velocity/position limits and the *entire* negative route.
    const alt=prepare({version:VERSION,cfg,objects,poses});
    if(!equal(alt.poses,poses))throw Error('Invalid motion');
    const judge=logPath(cfg,objects);
    for(const p of poses)judge.add(p);
    if(judge.events.length)continue;
    // Only replay observations through the original pre-contact clock.
    const prefix={...alt,poses:poses.slice(0,track.poses.length)};
    return {offset,forehead,original:track.poses.at(-1).lean,
      scene:{spec:prefix,positive:false},end:poses.at(-1).t};
  }
  return null;
}

export function identical(item,alternative){
  const {scene,record}=item;
  const a=course(scene),b=course(alternative.scene);
  if(!equal(a.cfg,b.cfg)||!equal(a.boxes,b.boxes)||a.poses.length!==b.poses.length)
    throw Error('Geometry changed');
  // Each sub-exposure sees the same mount. The same wear/noise record can
  // be reused: profile, target material, device movement and seed are fixed.
  const flat={at:()=>({dx:0,dy:0,ds:0,pitch:0,yaw:0,roll:0})};
  for(let i=0;i<record.frames.length;i++){
    if(!equal(exposure(a,flat,i,record.profile),exposure(b,flat,i,record.profile)))
      throw Error('Mount moved at sub-exposure');
  }
  // Force independent IMU reconstruction (it is cached by frame array).
  const left=replay(scene,record,primary,true);
  const right=replay(alternative.scene,{...record,frames:record.frames.slice()},primary,true);
  if(!equal(left.calibration,right.calibration)||!equal(left.ticks,right.ticks))
    throw Error('Public data changed');
  return left.ticks.length;
}

export function invisible(root,stage='field'){
  if(!['field','head'].includes(stage))throw Error('Expected field or head');
  const forehead=stage==='head',dir=join(root,'records',stage),{run,manifest}=open(dir);
  const scoreDir=join(root,'results',stage,'deploy'),result=open(scoreDir);
  if(result.manifest.meta.source!==run.digest)throw Error('Wrong source');
  const controls=new Map();
  const group=()=>({n:0,flipped:0,neutral:0,ticks:0,methods:{}});
  const total=group(),families={},samples=[];
  for(let i=0;i<run.count;i++){
    const inputs=read(dir,i),out=read(scoreDir,i);
    for(let j=0;j<inputs.length;j+=2){
      const item=inputs[j],{id,family}=item.scene,hit=out[j][0].hit;
      if(forehead?(!['left','right'].includes(hit)||item.scene.spec.motion!=='straight'):hit!=='head')continue;
      if(!controls.has(id))controls.set(id,counterfactual(item.scene,forehead));
      const alt=controls.get(id);
      const n=alt?identical(item,alt):0;
      if(alt&&item.record.unit.kind==='walk'){
        samples.push({pair:(i*manifest.meta.size+j)/2,id,family,
          original:alt.original,modified:alt.offset,hit,contact:out[j][0].stop,end:alt.end});
      }
      for(const row of [total,families[family]??=group()]){
        row.n++;
        if(alt){row.flipped++;row.neutral+=+(alt.offset===0);row.ticks+=n}
        for(const x of out[j])if(x.mode===primary){
          const r=row.methods[x.name]??={timely:0,lost:0,flippedTimely:0,flippedLost:0,
            flippedAlert:0,neutralTimely:0,neutralLost:0};
          r.timely+=+(x.outcome==='timely');r.lost+=+(x.related===null);
          if(!alt)continue;
          r.flippedTimely+=+(x.outcome==='timely');r.flippedLost+=+(x.related===null);
          r.flippedAlert+=+(x.first!==null);
          if(!alt.offset){r.neutralTimely+=+(x.outcome==='timely');r.neutralLost+=+(x.related===null)}
        }
      }
    }
  }
  if(total.n!==3*controls.size||total.flipped!==3*samples.length)throw Error('Missing gait');
  return {stage,digest:result.run.digest,geometries:controls.size,total,families,samples};
}

if(import.meta.main)console.log(JSON.stringify(invisible(...process.argv.slice(2))));
