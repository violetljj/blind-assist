// Online consumer of *already delivered* 60 Hz pose ticks and 15 Hz 8×8
// packets. No simulated scene, target labels, distances to boxes, future
// motion, measurement seed or IMU truth. The two factories share no state.
import {fastPoint,fitPoint,level} from './ribbon.mjs';
import {gate,resolve,tracker,relay,atShoulder} from './relay.mjs';
import {enclosed} from './dispatch.mjs';
import {DEPTH,SIGNAL,RULE} from './choices.mjs';

const quiet=Object.freeze({left:0,right:0,source:null,part:null,captured:null});
const EPS=1e-8;
const high=part=>part==='head'||part==='neck';

// The initial geometric conditions and empirical operating thresholds are
// locked separately. "regional" protects the part away from the anchor.
export function setting(cfg,quality,regional=false){
  const head=cfg.mount==='forehead';
  const rule=quality?SIGNAL:DEPTH;
  return {...rule,wide:regional&&head,head,
    reserve:regional&&!head&&quality ? .10 : 0,
    cut:quality&&regional&&head ? .63 : rule.cut};
}

// Optional shoulder rescue: a second independently delivered point agrees.
// Re-querying one 15 Hz measurement at 60 Hz must never manufacture support.
export function repeatedShoulder(){
  let last=null,prior=null;
  return fast=>{
    if(!fast.source||!atShoulder(fast))return false;
    if(!last||fast.captured>last.captured){prior=last;last=fast}
    return !!prior&&prior.part===fast.part&&fast.captured>prior.captured&&
      fast.captured-prior.captured<=.14&&Math.abs(fast.source[2]-prior.source[2])<=9&&
      Math.hypot(fast.source[0]-prior.source[0],fast.source[1]-prior.source[1])<=21;
  };
}

export function pointLane(cfg,params){
  const step=fastPoint(cfg),confirm=params.shoulders==='repeat'?repeatedShoulder():null;
  let latest,last=-Infinity,handed=-Infinity,received=-Infinity,recent=null,pending=null;
  return {
    // Post only completed auxiliary updates. Reject late duplicates,
    // results from the future and stale frame provenance at this boundary.
    receive(item,now){
      if(!Number.isFinite(now)||now<Math.max(last,received)-EPS||
         pending&&now>pending.t+EPS||!item||!Number.isFinite(item.t))return false;
      if(item.t<=handed||item.t>now+EPS||now-item.t>=.15-EPS)return false;
      const v=item.answer,score=v&&level(v);
      if(!v||!(score>=0&&score<=1))return false;
      if(score>=.45&&(!v.source||v.source.length!==3||!v.source.every(Number.isFinite)||
         !Number.isFinite(v.captured)||v.captured>item.t+EPS||
         item.t-v.captured>cfg.delay/1000+.21+EPS))return false;
      recent=Object.freeze({...v,source:v.source?Object.freeze(v.source.slice()):null});
      handed=item.t;received=now;
      return true;
    },
    // A non-null return is the final request for this tick: publish it
    // immediately. Do not render it a second time after the slow update.
    begin(p,f){
      if(pending||!Number.isFinite(p.t)||p.t<=last||p.t<received-EPS)throw Error('Out-of-order tick');
      if(f&&(f.t>p.t-cfg.delay/1000+EPS||latest&&f.t<=latest.t))
        throw Error('Undelivered, repeated or stale frame');
      last=p.t;
      if(f)latest=f;
      const fast=step(p,f),point=fitPoint(fast,p,cfg);
      const age=p.t-Math.max(0,handed);
      const robust=gate({point},params)&&(age>2/60+EPS||enclosed(p,latest,cfg,fast));
      const protect=confirm?confirm(fast):params.shoulders&&atShoulder(fast);
      const now=point&&(robust||params.wide&&!high(fast.part)||protect||age>=.15-EPS);
      const direct=now?fast:null;
      pending={direct,fast,t:p.t};
      return direct;
    },
    // Returns the one final decision, including a previously sent direct one.
    finish(){
      if(!pending)throw Error('Missing begin');
      const {direct,fast,t}=pending;
      pending=null;
      const age=t-Math.max(0,handed);
      const degraded=age>=.15-EPS;
      const answer=direct??(degraded?fast:recent??quiet);
      return {answer,early:!!direct,degraded,age};
    }
  };
}

export function spatialLane(cfg,model,params){
  if(!model)throw Error('A fitted model is required');
  const observe=tracker(cfg,model,params.variant);
  const aux={...params,bypass:false};
  return (p,f)=>{
    const state=observe(p,f);
    if(params.reserve)for(const a of state.options){
      if(high(a.c.part)!==params.head)a.confidence=Math.min(1,a.confidence+params.reserve);
    }
    return {t:p.t,answer:resolve(p,state,aux)};
  };
}

// Standalone low-latency version. Use the factories directly to put the
// spatial lane on a separate worker; point processing does not require it.
export function predictor(cfg,model=null,{regional=false,publish=null,variant='full',shoulders=false}={}){
  if(![true,false,'repeat'].includes(shoulders)||!model&&shoulders==='repeat')
    throw Error('Invalid shoulder mode');
  if(!model)return relay(cfg,null,shoulders?{...RULE,shoulders}:RULE,publish);
  const params={...setting(cfg,model.quality,regional),variant,shoulders};
  const front=pointLane(cfg,params),slow=spatialLane(cfg,model,params);
  return (p,f)=>{
    const direct=front.begin(p,f);
    if(direct&&publish)publish(direct,'point');
    if(!front.receive(slow(p,f),p.t))throw Error('Bad synchronous update');
    const {answer}=front.finish();
    if(!direct&&publish&&level(answer)>=.45)publish(answer,'occupancy');
    return answer;
  };
}
