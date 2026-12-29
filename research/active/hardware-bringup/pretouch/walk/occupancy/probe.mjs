// Pipe one walk/v2 run spec into this adapter to compare on a new route.
// Unlike the fixed study, use the supplied route through contact or end.
import {readFileSync} from 'node:fs';
import {prepare,simulate} from '../engine.mjs';
import {packet} from './harness.mjs';
import {policies} from './design.mjs';

const run=prepare(JSON.parse(readFileSync(0,'utf8').replace(/^\uFEFF/,'')));
const {height,speed,hold,delay,pitch,res,fov,mount,physics}=run.cfg;
if(!physics||mount!=='chest'||res!==8)
  throw Error('This comparison requires the physical 8x8 chest camera');
const calibration=Object.freeze({height,speed,hold,delay,pitch,res,fov,mount});
const methods=policies('p1');
const runners={},include=process.argv.includes('--all');
let prev=null,safe=null;
for(const name of Object.keys(methods)){
  if(name==='memory'||(!include&&!['p1','vote'].includes(name)))continue;
  const receive=methods[name](calibration);
  runners[name]=(p,f)=>{
    if(f!==prev){prev=f;safe=packet(f,pitch)}
    return receive(p,safe);
  };
}
const {result,policies:outputs}=simulate(run,{until:'contact',policies:runners});
console.log(JSON.stringify({camera:calibration,stop:result.stop,hit:result.hit,
  frames:result.frames,policies:outputs}));
