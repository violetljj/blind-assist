// The primary proposal uses one compact readout, not an oracle count of
// the complete delay histogram. Input is either a finite calibrated band
// or ONLY the 64 distances. The latter is the normal-module fallback.
import {reader} from './flow.mjs';
import {predictor} from '../sweep/online.mjs';
import {offsetPose} from '../sweep/hints.mjs';
import {validate} from './shoot.mjs';
import {positions,supplement} from './supplement.mjs';
import {bandReader} from './weak.mjs';

export const candidate=Object.freeze({pitch:10,exposure:22,hz:10});
export function assistance({height,delay=33,mode='distance',timing=candidate},model){
  if(!['distance','band','star'].includes(mode)||!model||model.quality)throw Error('Bad channel');
  const profile=validate(timing);
  if(profile.mount!=='chest')throw Error('Expected chest mount');
  const input=reader(height,timing,delay),main=predictor(input.cfg,model);
  const extra=mode==='distance'?null:bandReader(profile,mode==='star');
  const add=supplement(input.cfg,{zone:'centre',hz:profile.hz});
  return (now,received=null,headCm=0)=>{
    if(!Number.isFinite(headCm)||Math.abs(headCm)>13)throw Error('Invalid head position');
    let packet=received,counts,ambient;
    if(received&&extra)({counts,ambient,...packet}=received);
    if(packet&&'signal' in packet)throw Error('Use the depth-only input');
    const {p,f,health,age,speed}=input.tick(now,packet);
    const pose=headCm?offsetPose(p,headCm,false):p;
    const base=main(pose,f);
    const hits=f&&extra?positions(f,extra({t:packet.t,depth:packet.depth,counts,ambient})):[];
    const answer=extra?add(pose,f,base,hits):base;
    return {t:now,health,age,speed,base,answer,added:answer!==base};
  };
}
