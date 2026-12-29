// Offline comparisons, using unchanged paired v2/occupancy scoring.
// Rerunning the same record with different extrinsics doesn't resample a photon.
import {policies} from '../occupancy/design.mjs';
import {score} from '../occupancy/harness.mjs';
import {replay as peaks} from './peaks.mjs';
import {bodyEstimate,worldPolicies} from './blind-body.mjs';

import {evidence,decide,level,fastPoint} from './ribbon.mjs';
import {lanes} from './lanes.mjs';
import {tracker,resolve,gate} from './relay.mjs';
import {condition} from './condition.mjs';
import {pipeline,decision,recheck,guarded} from './dispatch.mjs';
import {DEPTH,SIGNAL} from './choices.mjs';
import {timeOverride} from './acquisition.mjs';
import {travel} from './travel.mjs';
import {predictor} from './online.mjs';
import {adapters,makeHint,expand} from './hints.mjs';
import {course} from './stream.mjs';

export function replay(scene,record,mode,quality=false){
  const [route,...modifiers]=mode.split('+');
  const [base,ms,...duplicate]=route.split('@');
  const [view,variant,...rest]=base.split('/');
  if(rest.length||duplicate.length)throw Error('Bad observation adapter');
  if(ms!==undefined)record=timeOverride(record,Number(ms));
  const obs=peaks(scene,record,view,quality);
  let masked=variant?bodyEstimate(obs,variant):obs;
  const rate=modifiers.filter(m=>['nominal','brisk','flow','buffer'].includes(m));
  if(rate.length>1||rate.length&&variant!=='straight')throw Error('Invalid travel mode');
  if(rate.length)masked=travel(masked,rate[0]);
  masked.unit.mode=mode;
  const hints=modifiers.filter(m=>adapters.includes(m));
  if(hints.length>1||hints.length&&variant!=='straight')throw Error('Invalid displacement mode');
  const [hint]=hints;
  const out=condition(masked,record,modifiers.filter(m=>m!==rate[0]&&m!==hint));
  if(!hint)return out;
  if(hint.startsWith('span'))return {...out,span:Number(hint.slice(4))};
  return makeHint(out,course(scene).poses,hint);
}

const old=policies('p1');
export function methods(){
  return {p1:fastPoint,vote:old.vote,lanes:c=>lanes(c),
    none:c=>lanes(c,'none'),all:c=>lanes(c,'all'),one:c=>lanes(c,'one')};
}

// Share per-tick candidate extraction across parameter variations, never
// between trajectories and never from a later clock tick.
function rankers(model,config,group){
  if(group==='online')return Object.fromEntries(Object.entries(config)
    .map(([name,options])=>[name,cfg=>predictor(cfg,model,options)]));
  let step,stamp,state;
  const schedule=['schedule','recheck','guarded'].includes(group);
  return Object.fromEntries(Object.entries(config).map(([name,params])=>[name,cfg=>{
    step??=schedule?pipeline(cfg,model,model.quality?SIGNAL:DEPTH):
      group?tracker(cfg,model,group):evidence(cfg,model);
    return (p,f)=>{
      if(p!==stamp){stamp=p;state=step(p,f)}
      if(group==='guarded')return guarded(state,params,cfg.mount==='forehead');
      if(schedule)return group==='recheck'?recheck(state,params):decision(state,params);
      const answer=group?resolve(p,state,params):decide(p,state,params);
      if(group&&gate(state,params)&&state.fast!==answer)throw Error('Replaced immediate point');
      if(params.guard==='locked'&&level(state.fast)>=.45&&level(answer)<.45)
        throw Error('Fast-channel veto in locked branch');
      return answer;
    };
  }]));
}

export const operating=kind=>kind==='static'?'fixed':'imu';
export function compare(item,mode,ctx,trace=null){
  const {record,scene}=item;
  const result=[];
  const obs=replay(scene,record,mode);
  const base=methods();
  const run={};
  for(const name of ctx.base){
    if(!base[name]||name==='vote'&&mode.includes(':both'))throw Error('Bad method '+name);
    run[name]=base[name];
  }
  for(const {model,config,group} of ctx.branches){
    if(!model?.quality)Object.assign(run,rankers(model,config,group));
  }
  if(obs.span&&ctx.branches.some(b=>b.group!=='online'))
    throw Error('Expanding a shared ranking state is not allowed');
  const receive=(stream,methods)=>{
    if(stream.span)methods=Object.fromEntries(Object.entries(methods).map(
      ([key,make])=>[key,expand(make,stream.span)]));
    return score(stream,worldPolicies(stream,methods),trace);
  };
  if(Object.keys(run).length)result.push(...receive(obs,run));
  let measured;
  for(const {model,config,group} of ctx.branches)if(model?.quality){
    measured??=replay(scene,record,mode,true);
    result.push(...receive(measured,rankers(model,config,group)));
  }
  return result;
}

export function operatingModes(unit,view){
  if(Array.isArray(view)&&view.length&&new Set(view).size===view.length)return view;
  if(view==='attitudes')return ['fixed','start','imu','attitude','oracle'];
  if(view==='standard')return [operating(unit.kind)];
  if(view==='echo')return ['',':near',':far',':both'].map(s=>operating(unit.kind)+s);
  if(view==='body')return ['','/noLean','/rigid','/straight'].map(s=>operating(unit.kind)+s);
  if(view==='returns')return ['',':near',':far',':both',':near60',':both60']
    .map(s=>operating(unit.kind)+s);
  throw Error('Unknown view '+view);
}

export function sweep(item,ctx){
  return operatingModes(item.record.unit,ctx.view).flatMap(mode=>compare(item,mode,ctx));
}
