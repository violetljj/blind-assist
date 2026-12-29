// The online boundary is receiver.tick(t, packet). No ground truth, future
// motion or visibility annotation is accessible through that boundary.
import {receiver} from '../sweep/wearable.mjs';
import {predictor} from '../sweep/online.mjs';
import {offsetPose} from '../sweep/hints.mjs';
import {fastPoint} from '../sweep/ribbon.mjs';
import {thin} from './thin.mjs';
import {thinSignal} from './thin-signal.mjs';
import {mergeWeak} from './weak.mjs';
import {rigidOrigin,validate} from './shoot.mjs';

export const crop=['low','line','track','window'];
export function chooseDepth(raw,channel){
  if(channel==='main')return raw;
  if(crop.includes(channel))return mergeWeak(raw,channel);
  if(raw.focus&&Object.hasOwn(raw.focus,channel)){
    // Keep the original firmware output separate from the inserted estimates.
    return mergeWeak({...raw,weak:{window:raw.focus[channel]}},'window');
  }
  if(channel==='mask')return {...raw,depth:raw.depth.map((d,z)=>z<48?d:0),
    signal:raw.signal?.map((d,z)=>z<48?d:0)};
  if(channel!=='near')throw Error('Unsupported optical view');
  const depth=raw.depth.slice(),signal=raw.signal?.slice();
  for(const [z,d] of raw.secondary.entries()){
    if(d>0&&depth[z]-d>=60){
      depth[z]=d;
      if(signal)signal[z]=raw.secondarySignal[z];
    }
  }
  return {...raw,depth,signal};
}

export function reader(height,opt={},delay=33,signal=false){
  const profile=validate(opt);
  const mount=profile.mount==='chest'?'chest':'forehead';
  return receiver({height,mount,signal,delay},profile,
    profile.mount==='forehead'?rigidOrigin(profile.pitch):null);
}
export function extend(cfg,method){
  if(method==='thin')return thin(cfg);
  if(method==='ratio')return thinSignal(cfg);
  if(method==='bare'||method==='single')return thin(cfg,{variant:method});
  throw Error('Unknown edge policy '+method);
}

// Share exactly the same main predictor across the optional non-vetoing
// extensions, if all of them use the same head displacement.
export function headReader(cfg,model,methods){
  const core=predictor(cfg,model),head=cfg.mount==='forehead';
  const extra=Object.fromEntries(methods.filter(k=>k!=='D').map(k=>[k,extend(cfg,k)]));
  let stamp,pose,answer;
  return (name,cm,p,f)=>{
    if(!Number.isFinite(cm)||Math.abs(cm)>13)throw Error('Invalid head offset');
    if(stamp!==p){
      stamp=p;pose=cm?offsetPose(p,cm,head):p;
      answer=core(pose,f);
    }
    if(name==='D')return answer;
    const v=extra[name](pose,f,answer);
    if(Math.max(answer.left,answer.right)>=.45&&v!==answer)throw Error('Revoked liveD alert');
    return v;
  };
}

export function baseline(cfg,key){
  if(key==='p1')return fastPoint(cfg);
  if(key==='R')return predictor(cfg);
  throw Error('Unknown baseline '+key);
}
