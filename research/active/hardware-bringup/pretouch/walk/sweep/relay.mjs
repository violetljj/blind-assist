// Two-stage policy. A deep point is published BEFORE the occupancy update.
// Even after immediate publication we advance the auxiliary tracks, but
// cannot suppress or reassign that point. Marginal points may be vetoed.
import {fastPoint,fitPoint,evidence,level} from './ribbon.mjs';
import {lanes} from './lanes.mjs';

const quiet=Object.freeze({left:0,right:0,source:null,captured:null,part:null});

export const atShoulder=v=>v?.part==='left'||v?.part==='right';

export function gate({point,fast},params){
  if(!point||params.bypass===false)return false;
  if(params.shoulders&&atShoulder(fast))return true;
  return params.lock===true||point.d<=-(params.core??3.25)||
    point.ttc<=.42&&point.d<=-1.8;
}

export function tracker(cfg,model,variant='full'){
  const instant=fastPoint(cfg),lane=lanes(cfg,variant);
  const collect=model?evidence(cfg,model):null;
  let prior,run=0;
  return (p,f,early)=>{
    const fast=instant(p,f),point=fitPoint(fast,p,cfg);
    const quick={point,fast};
    if(early)early(quick);
    if(point&&(!prior||fast.captured>prior.t)){
      const fresh=prior&&fast.captured-prior.t<.14&&Math.abs(prior.s-point.s)<=8&&
        Math.hypot(point.x-prior.x,point.y-prior.y)<=15;
      run=fresh?run+1:1;
      prior={...point,t:fast.captured};
    }
    const support=lane(p,f);
    if(!collect)return {...quick,support,run};
    const state=collect(p,f,quick);
    for(const item of state.options){
      const {c}=item;
      item.agree=support.source&&Math.abs(support.source[2]-c.s)<=9&&
        Math.hypot(c.x-support.source[0],c.y-support.source[1])<=21;
    }
    return {...state,support,run};
  };
}

export function resolve(p,state,params){
  if(gate(state,params))return state.fast;
  const {fast,point,support,options,run}=state;
  if(!options){
    if(level(support)>=.45)return support;
    if(point&&point.ttc<=params.horizon&&point.d<=-params.margin&&run>=params.repeats)
      return fast;
    return quiet;
  }
  let best=quiet,top=-Infinity;
  for(const {c,ttl,confidence,agree} of options){
    if(ttl>params.horizon||ttl<-.09)continue;
    // Higher bar when early, lower for a newly visible near surface.
    const close=ttl<=.72,short=c.inputs[26]<=2;
    const near=close||short&&ttl<=1.02;
    const bonus=(agree?params.credit:0)+(near?params.relief:0);
    const cost=ttl>1.02?params.caution:0;
    if(confidence+bonus<params.cut+cost)continue;
    const rank=confidence+.06*(1-ttl)+(agree ? .03 : 0);
    if(rank<=top)continue;
    top=rank;
    const v=.45+.5*Math.max(0,confidence);
    best={left:c.x<=p.x?v:0,right:c.x>=p.x?v:0,
      part:c.part,captured:c.t,source:[c.x,c.y,c.s]};
  }
  return best;
}

// emit is optional. One event at most per clock tick; no callback on silence.
// Sources from earlier frames stay bound to their original capture time.
export function relay(cfg,model,params,emit=null){
  const step=tracker(cfg,model,params.variant);
  return (p,f)=>{
    let direct=null;
    const state=step(p,f,quick=>{
      if(gate(quick,params)){
        direct=quick.fast;
        if(emit)emit(direct,'point');
      }
    });
    if(direct)return direct;
    const answer=resolve(p,state,params);
    if(emit&&level(answer)>=.45)emit(answer,'occupancy');
    return answer;
  };
}
