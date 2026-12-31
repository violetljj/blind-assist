// Paired pure-IMU development. This command never invokes the ToF renderer.
import assert from 'node:assert/strict';
import {fixtures} from '../filament/neck-bench.mjs';
import {neckRig} from '../filament/neck-rig.mjs';
import {neckReader} from '../filament/neck.mjs';
import {inertialReader} from './inertial.mjs';

const matrix=[[24,7917,'normal'],[6,109067,'stress'],[6,169312,'normal']];
function* walks(){
  for(const [n,seed,name] of matrix){
    for(const {poses,profile,key,mode,kind,type} of fixtures(n,seed,[name])){
      const rig=neckRig(poses,key,profile),series={head:[],chest:[]};
      for(let k=-100;k<=400;k++){
        series.head.push(rig.head(k));
        series.chest.push(rig.chest(k));
      }
      yield {seed,name,mode,kind,type,series,target:poses.map(p=>p.lean)};
    }
  }
}
const side=x=>abs(x)<3?0:Math.sign(x);
const abs=Math.abs;
export function study(records=walks()){
  const rows={},results=[];
  for(const {seed,name,mode,kind,type,series,target} of records){
    const input={head:k=>series.head[k+100],chest:k=>series.chest[k+100]};
    const condition=name==='normal'?'room':'hard';
    const baseline=neckReader(input,name),read=inertialReader(input,condition);
    const delayed=inertialReader(input,condition,{preview:false});
    const events=inertialReader(input,condition,{initial:false});
    const scores={};
    for(const [i,y] of target.entries()){
      const t=i/60,old=baseline(t),x=read(t);
      assert.equal(x.index,old.index);
      assert.equal(x.fused,old.fused);
      const methods={old:old.fused,full:x.cm,noPreview:delayed(t).cm,noEarly:events(t).cm};
      for(const [k,v] of Object.entries(methods)){
        const r=scores[k]??={n:0,sum:0,large:0,wrong:0,opposite:0};
        assert.ok(Number.isFinite(v)&&abs(v)<=13);
        const e=abs(y-v);
        r.n++;r.sum+=e;r.large+=+(e>5);
        r.wrong+=+(side(y)!==side(v));
        r.opposite+=+(side(y)*side(v)<0);
      }
    }
    results.push({seed,name,mode,kind,type,scores});
    for(const g of ['all',mode,kind,type]){
      const group=(rows[seed]??={})[g]??={runs:0};
      group.runs++;
      for(const [k,v] of Object.entries(scores)){
        const counts=group[k]??={};
        for(const m in v)counts[m]=(counts[m]??0)+v[m];
      }
    }
  }
  for(const groups of Object.values(rows))for(const group of Object.values(groups))
    for(const [k,r] of Object.entries(group))if(k!=='runs')r.mae=r.sum/r.n;
  return {rows,results};
}
if(import.meta.main)console.log(JSON.stringify(study()));
