// Privileged diagnostic. Never offer an oracle as a deployed policy.
// Compare current true offset, or (more strongly) future contact-time
// offset held fixed, without granting any knowledge of optical surfaces.
import assert from 'node:assert/strict';
import {bodyMotion,cues,zero} from './head.mjs';
import {sources as source,selected} from './selected.mjs';
import {course} from '../filament/wires.mjs';

export const sources=['head','../filament/bridge','selected',...source];
export const channels={three:selected()};
export function blocks(source,size){
  assert.equal(source,'fresh');
  // Paired cases only.
  return Array.from({length:2880/size},(_,i)=>i<2304/size?i:i+384/size);
}
export function prepare(entry,i,ctx){
  const motion=bodyMotion(entry,i,ctx),{poses}=motion;
  // Use the same fixed offset on both sides, even for the near miss.
  const final=course(entry.scenes[0]).poses.at(-1).lean;
  return cues(motion,{centre:zero(motion),truth:{cm:poses.map(p=>p.lean)},
    future:{cm:poses.map(()=>final)}});
}
