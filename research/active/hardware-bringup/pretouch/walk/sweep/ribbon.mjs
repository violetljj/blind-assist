// Fast point trigger + a small auxiliary ranker of local swept surfaces.
// The optical front-end remains single-return. Preserve the original exact
// p1 trigger as an independent channel, even in the cautious variants.
import {body,RATE} from '../../model.mjs';
import {points} from '../occupancy/points.mjs';
import {surfaces,schema} from './surfaces.mjs';
import {probability} from './trees.mjs';

const EPS=1e-8;
export function fastPoint(c){
  const make=speed=>points({...c,speed},{duration:0,padding:0,advance:1.15});
  let rate=c.speed,step=make(rate);
  return (p,f)=>{
    // A new closing speed can only be observed with a new delivered packet.
    // p1 never retains older packets after accepting a fresh one.
    if(f&&p.rate!==undefined&&rate!==p.rate){
      rate=p.rate;
      step=make(rate);
    }
    return step(p,f);
  };
}
export const level=v=>Math.max(v.left,v.right);
const none=Object.freeze({left:0,right:0,source:null,part:null,captured:null});

export function fitPoint(fast,p,cfg){
  if(!fast.source)return null;
  const [x,y,s]=fast.source;
  const a=body(cfg.height-p.duck,p.lean).find(f=>f.id===fast.part);
  const q=((x-p.x-a.p[0])/a.r[0])**2+((y-a.p[1])/a.r[1])**2;
  const ttc=(s-p.s-a.r[2]*Math.sqrt(Math.max(0,1-q)))/(p.rate??cfg.speed);
  return {x,y,s,d:(Math.sqrt(q)-1)*Math.min(a.r[0],a.r[1]),ttc};
}

function near(a,b){
  return Math.abs(a.s-b.s)<=9&&Math.abs(a.x-b.x)<=21&&Math.abs(a.y-b.y)<=21;
}

export function evidence(cfg,model){
  const {fields,extras}=schema(model.edge);
  if(model.names.join('/')!==[...fields,...(model.quality?extras:[])].join('/'))
    throw Error('Feature schema changed');
  const collect=surfaces(cfg,model.quality,model.edge),instant=fastPoint(cfg);
  let prior=[],last=-Infinity;
  return (p,f,quick=null)=>{
    const fast=quick?.fast??instant(p,f),point=quick?quick.point:fitPoint(fast,p,cfg);
    if(f&&f.t>last+EPS&&f.t<=p.t+EPS){
      last=f.t;
      const current=collect(p,f);
      for(const c of current){
        c.conf=probability(model.trees,c.inputs);
        c.base=p;
      }
      // Allow old evidence to bridge a short dropout but not to overrule
      // an updated observation of the same patch or a changed body pose.
      prior=current.concat(prior.filter(c=>last-c.t<=.20+EPS&&!current.some(d=>near(c,d))));
    }
    let corroboration=0;
    const options=[];
    for(const c of prior){
      const age=p.t-c.t-cfg.delay/1000;
      if(age>.20+EPS||Math.abs(c.base.x-p.x)>4||Math.abs(c.base.lean-p.lean)>3||
        Math.abs(c.base.duck-p.duck)>3)continue;
      const ttl=(c.s-p.s-c.reach)/(p.rate??cfg.speed);
      if(c.s<p.s-12||ttl>1.4)continue;
      const confidence=c.conf-Math.max(0,age-1/RATE)*.7;
      if(point&&near(c,point)&&confidence>corroboration){
        corroboration=confidence;
      }
      options.push({c,ttl,confidence});
    }
    return {point,fast,options,corroboration};
  };
}

// 'locked' may add requests but cannot veto a single p1 request.
// 'core' gives immediate passage to deeply penetrating points; only marginal
// points need supporting evidence. 'aux' uses the surface prediction alone.
export function decide(p,{fast,point,options,corroboration},params){
  const {guard,cut,horizon}=params;
  let chosen=null,rank=-Infinity;
  if(point&&(guard==='locked'||guard==='core'&&
    (point.d<=-4||corroboration>=cut||point.ttc<=.42&&point.d<=-1.8))){
    rank=corroboration+.075+.06*(1-point.ttc);
    chosen=fast;
  }
  for(const {c,ttl,confidence} of options){
    if(ttl>horizon||confidence<cut)continue;
    const utility=confidence+.06*(1-ttl);
    if(utility>rank){
      const value=.45+.5*confidence;
      chosen={left:c.x<=p.x?value:0,right:c.x>=p.x?value:0,
        part:c.part,captured:c.t,source:[c.x,c.y,c.s]};
      rank=utility;
    }
  }
  return chosen??none;
}

export function ribbon(cfg,model,params){
  const observe=evidence(cfg,model);
  return (p,f)=>decide(p,observe(p,f),params);
}
