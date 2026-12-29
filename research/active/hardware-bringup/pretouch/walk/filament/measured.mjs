// Standalone exploratory policy. Never feed support labels from the
// offline judge to the predictor. Test whether a bridge interpolated by
// the spatial lane really needs to activate before a physical zone does.
import {predictor} from '../sweep/online.mjs';
import {offsetPose} from '../sweep/hints.mjs';
import {body} from '../../model.mjs';
import {positions,supplement} from './supplement.mjs';
import {layouts,compactReader} from './transport.mjs';

const quiet=Object.freeze({left:0,right:0,source:null,captured:null,part:null});
const active=q=>Math.max(q.left,q.right)>=.45;
const near=(u,v)=>Math.abs(u[0]-v[0])<1e-6&&Math.abs(u[1]-v[1])<1e-6&&Math.abs(u[2]-v[2])<1e-6;
export const guards=['all','measured','head','inside','deep','crown'];

export function reviewSupport(history,base,p,height){
  if(!active(base))return {accepted:guards,kind:'quiet'};
  const pts=history.get(base.captured);
  if(!pts)throw Error('Missing capture in point history');
  const q=base.source;
  if(pts.some(v=>near(q,v)))return {accepted:guards,kind:'point'};
  const accepted=['all'];
  if(base.part!=='head')accepted.push('head','inside','deep','crown');
  else{
    const h=body(height-p.duck,p.lean)[0];
    const radial=v=>Math.hypot((v[0]-p.x-h.p[0])/h.r[0],(v[1]-h.p[1])/h.r[1]);
    if(pts.some(v=>Math.abs(v[2]-q[2])<=8&&radial(v)<=1))accepted.push('inside');
    if(radial(q)<=.72)accepted.push('deep');
    if(q[1]<=height-p.duck-8)accepted.push('crown');
  }
  return {accepted,kind:'between'};
}

// The only inputs are the receiver's released pose and processed frame,
// an optional small count packet and optional measured lateral shift.
// All guards operate on the same call to the point + occupancy predictor.
export function alternatives(cfg,profile,model,layout='trim'){
  if(!Object.hasOwn(layouts,layout)||profile.mount!=='chest'||profile.hz!==10)
    throw Error('Expected the 10 Hz chest input');
  const history=new Map(),read=compactReader(profile,layouts[layout]);
  let direct=null;
  const main=predictor(cfg,model,{publish:(v,lane)=>{if(lane==='point')direct=v}});
  const extra=supplement(cfg,{zone:'centre',hz:profile.hz});
  return (p,f,band=null,cm=0)=>{
    if(!Number.isFinite(cm)||Math.abs(cm)>13||band&&!f)throw Error('Bad auxiliary input');
    const pose=cm?offsetPose(p,cm,false):p;
    let hits=[];
    if(f){
      history.set(f.t,f.points);
      for(const k of history.keys())if(k<f.t-1)history.delete(k);
      if(band){
        const {counts,ambient}=band;
        const triples=read({t:f.t,depth:f.views[0].depth,counts,ambient});
        hits=positions(f,triples);
      }
    }
    direct=null;
    const base=main(pose,f),{accepted,kind}=reviewSupport(history,base,pose,cfg.height);
    if(direct&&(kind!=='point'||direct!==base))throw Error('Fast point modified');
    const rescue=extra(pose,f,quiet,hits),answers={};
    for(const guard of guards){
      const keep=accepted.includes(guard);
      const d=keep?base:quiet;
      answers[guard]=d;
      answers[guard+'Plus']=active(d)?d:active(rescue)?rescue:d;
    }
    return {kind,answers,hits};
  };
}
