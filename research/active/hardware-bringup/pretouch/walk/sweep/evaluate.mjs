// Offline comparisons, using unchanged paired v2/occupancy scoring.
// Rerunning the same record with different extrinsics doesn't resample a photon.
import {policies} from '../occupancy/design.mjs';
import {score} from '../occupancy/harness.mjs';
import {replay} from './peaks.mjs';
import {evidence,decide,level,fastPoint} from './ribbon.mjs';
import {lanes} from './lanes.mjs';

const old=policies('p1');
export function methods(){
  return {p1:fastPoint,vote:old.vote,lanes:c=>lanes(c),
    none:c=>lanes(c,'none'),all:c=>lanes(c,'all'),one:c=>lanes(c,'one')};
}

// Share per-tick candidate extraction across parameter variations, never
// between trajectories and never from a later clock tick.
function rankers(model,config){
  let step,stamp,state;
  return Object.fromEntries(Object.entries(config).map(([name,params])=>[name,cfg=>{
    step??=evidence(cfg,model);
    return (p,f)=>{
      if(p!==stamp){stamp=p;state=step(p,f)}
      const answer=decide(p,state,params);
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
    if(!base[name]||name==='vote'&&mode.endsWith(':both'))throw Error('Bad method '+name);
    run[name]=base[name];
  }
  for(const {model,config} of ctx.branches){
    if(!model.quality)Object.assign(run,rankers(model,config));
  }
  if(Object.keys(run).length)result.push(...score(obs,run,trace));
  for(const {model,config} of ctx.branches)if(model.quality)
    result.push(...score(replay(scene,record,mode,true),rankers(model,config),trace));
  return result;
}

export function operatingModes(unit,view){
  if(Array.isArray(view)&&view.length&&new Set(view).size===view.length)return view;
  if(view==='attitudes')return ['fixed','start','imu','attitude','oracle'];
  if(view==='standard')return [operating(unit.kind)];
  if(view==='echo')return ['' ,':near',':far',':both'].map(s=>operating(unit.kind)+s);
  throw Error('Unknown view '+view);
}

export function sweep(item,ctx){
  return operatingModes(item.record.unit,ctx.view).flatMap(mode=>compare(item,mode,ctx));
}
