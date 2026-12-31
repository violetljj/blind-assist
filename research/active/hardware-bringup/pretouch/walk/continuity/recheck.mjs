import assert from 'node:assert/strict';
export {prepare} from './heads.mjs';
import {sources as base} from './heads.mjs';
export const sources=[...base,'heads'];
export function blocks(source,size){
  assert.equal(source,'fresh');assert.equal(size,16);
  return Array.from({length:576/size},(_,i)=>(1152+576)/size+i);
}
