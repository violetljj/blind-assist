// Offline replay adapter, not a motion estimator. Undo ONLY the base translation
// that stream.replay supplied at acquisition. Keep mount correction and raw ranges.
import {project} from './optical.mjs';

function rebase(f,p,height,straight){
  const points=[];
  const views=f.views.map(v=>{
    const dy=v.y-(height-p.duck-41);
    const view=Object.freeze({...v,x:straight?v.x-p.x:v.x,y:height-41+dy});
    // Never reuse world points with the old origin. Keep peaks.replay's order.
    for(const depth of [v.depth,v.secondary]){
      if(depth)for(const point of project({t:f.t,depth},view).points)
        points.push(Object.freeze(point));
    }
    return view;
  });
  return Object.freeze({t:f.t,views:Object.freeze(views),points:Object.freeze(points)});
}

export function bodyEstimate(obs,variant){
  if(!['noLean','rigid','straight'].includes(variant))
    throw RangeError('Unknown body estimate '+variant);
  const straight=variant==='straight',keepDuck=variant==='noLean';
  const calibration=Object.freeze({...obs.calibration});
  let sample=0;
  const ticks=obs.ticks.map(({p,f},i)=>{
    const estimate=Object.freeze({t:p.t,s:p.s,x:straight?0:p.x,lean:0,duck:keepDuck?p.duck:0});
    // Replay checks strict sample-time equality. Never look beyond delivery i
    // or use the current body translation for an older exposure.
    if(f&&!keepDuck){
      while(sample<i&&obs.ticks[sample].p.t<f.t)sample++;
      const capture=obs.ticks[sample].p;
      if(capture.t!==f.t)throw Error('Body estimate: missing acquisition pose');
      f=rebase(f,capture,calibration.height,straight);
    }
    return {p:estimate,f};
  });
  // A warning names a measured point in the chosen local frame. Only the
  // offline judge translates this *already published* support back to the
  // box frame, using its exposure timestamp, never the alert timestamp.
  const origins=new Map();
  for(const {p} of obs.ticks)origins.set(p.t,[straight?p.x:0,keepDuck?0:-p.duck]);
  return {...obs,unit:{...obs.unit},calibration,ticks,origins};
}

export function worldPolicies(obs,policies){
  if(!obs.origins)return policies;
  return Object.fromEntries(Object.entries(policies).map(([name,make])=>[name,cfg=>{
    const receive=make(cfg);
    return (p,f)=>{
      const v=receive(p,f);
      if(!v.source)return v;
      const [dx,dy]=obs.origins.get(v.captured);
      const [x,y,s]=v.source;
      return {...v,source:[x+dx,y+dy,s]};
    };
  }]));
}
