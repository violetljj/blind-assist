// JSONL bridge for already-calibrated data. It does not probe any devices.
import {createInterface} from 'node:readline';
import {wearable} from './wearable.mjs';
import {expected} from './choices.mjs';
import {context} from './run.mjs';
import {pulser,width} from './pulses.mjs';

function getFit(root,policy){
  if(policy==='R')return null;
  if(!['liveD','armD','regionalQ'].includes(policy))throw Error('Unknown policy');
  if(!root)throw Error('Specify the study root to load a fitted model');
  const name=policy==='regionalQ'?'qb':'db';
  const branch={name,config:{},sha:expected[name]};
  return context(root,{base:[],branches:[branch]}).branches[0].model;
}

export function session(root){
  let tick=null,lane=null,emit=null;
  return request=>{
    if(!request||typeof request!=='object'||Array.isArray(request))throw Error('Expected an object');
    if(Object.hasOwn(request,'start')){
      // A rejected new route must not silently keep the previous route live.
      tick=null;emit=null;lane=null;
      if(!request.start||typeof request.start!=='object'||Array.isArray(request.start))
        throw Error('Invalid start record');
      if(Object.keys(request).some(key=>!['start','policy','pulse'].includes(key)))
        throw Error('Unexpected option');
      const pulse=request.pulse===undefined?null:pulser(request.pulse);
      const policy=request.policy??'R';
      const options={regional:policy==='regionalQ',shoulders:policy==='armD',publish:(_,name)=>{lane=name}};
      tick=wearable(request.start,getFit(root,policy),options);
      emit=pulse;
      return {policy,ready:true,...(tick.alignment?{alignment:tick.alignment}:{})};
    }
    if(!tick)throw Error('Send a start record first');
    if(Object.keys(request).some(key=>!['t','frame'].includes(key)))throw Error('Unexpected tick field');
    lane=null;
    const result=tick(request.t,request.frame);
    if(emit)result.pulseSeconds=emit(request.t,result.answer).source?width:0;
    return {...result,lane};
  };
}

if(import.meta.main){
  const feed=session(process.argv[2]);
  for await(const line of createInterface({input:process.stdin,crlfDelay:Infinity})){
    if(!line.trim())continue;
    try{console.log(JSON.stringify({ok:true,...feed(JSON.parse(line.replace(/^\uFEFF/,'')))}))}
    catch(e){console.log(JSON.stringify({ok:false,error:e.message}))}
  }
}
