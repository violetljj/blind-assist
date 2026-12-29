// Read-only follow-up in the compact 66 ms configuration. Verify the
// unmodified controls against the prior replay, then inspect each family.
import assert from 'node:assert/strict';
import {join} from 'node:path';
import {open,read} from '../sweep/pool.mjs';
import {worldPolicies} from '../sweep/blind-body.mjs';
import {score} from '../occupancy/harness.mjs';
import {loadModel} from './scores.mjs';
import {playback} from './judge.mjs';
import {validate} from './shoot.mjs';
import {keys,region,layouts} from './transport.mjs';
import {alternatives} from './measured.mjs';
import {compare,summarize} from './report.mjs';
import {episode} from './onset.mjs';
import {crown,settings} from './crown.mjs';

const names=['original',...settings],cut=region(layouts.trim);
function checkOne(model,opt,entry,i,row){
  const scene=entry.scenes[i],record=entry.records[i];
  const obs=playback(scene,record,opt,{delay:66});
  const evaluate=alternatives(obs.calibration,validate(opt),model),step=crown(obs.calibration.height);
  let index=0;
  const ticks=obs.ticks.map(({p,f})=>{
    let band=null;
    if(f){
      const {raw}=record.frames[index++];
      assert.equal(raw.t,f.t);
      band={ambient:raw.ambient,counts:cut(raw.band)};
    }
    const data=evaluate(p,f,band);
    const decisions=step(p,f,data);
    return {p,f:f&&{t:f.t,points:f.points.concat(data.hits.map(x=>x.source))},decisions};
  });
  const logs={},rules={},strict={};
  for(const name of names){
    logs[name]=[];
    rules[name]=()=>{
      let j=0;
      return p=>{
        const tick=ticks[j++];
        assert.equal(tick.p.t,p.t);
        return tick.decisions[name];
      };
    };
  }
  const alarms={};
  for(const v of score({...obs,ticks},worldPolicies(obs,rules),(k,e)=>logs[k].push(e))){
    const {name,first,firstId,related,part,seconds,bursts,held,outcome,lead}=v;
    alarms[name]={first,firstId,related,part,seconds,bursts,held,outcome,lead};
    strict[name]=+episode(logs[name],obs.stop,scene.positive).strictFirst;
  }
  assert.deepEqual(alarms.original,row.views.trim.alarms.allPlus);
  assert.equal(strict.original,row.views.trim.strict.allPlus);
  assert.equal(row.positive,scene.positive);
  return {...row,views:{trim:{alarms,point:null,echo:null,strict}}};
}

export function check(root,key){
  if(!keys.slice(0,2).includes(key))throw Error('Expected one of the two 10 Hz rectangle sets');
  const records=join(root,'records',key),reference=join(root,'measured',key);
  const {run,manifest}=open(records),before=open(reference),rows=[];
  const model=loadModel(join(root,'..','sweep-20261230'));
  assert.equal(run.digest,before.manifest.meta.source);
  assert.equal(run.count,before.run.count);
  for(let i=0;i<run.count;i++){
    const block=read(reference,i);
    for(const [j,e] of read(records,i).entries()){
      assert.equal(e.scenes[0].id,block[j][0].id);
      rows.push(e.scenes.map((_,k)=>checkOne(model,manifest.meta.opt,e,k,block[j][k])));
    }
  }
  assert.equal(rows.reduce((s,p)=>s+p.length,0),manifest.meta.trials);
  const groups=summarize(rows),paired={};
  for(const [group,pairs] of Map.groupBy(rows,p=>p[0].group)){
    const m=paired[group]={};
    for(const name of names){
      const k='trim/'+name;
      groups[group][k].strict=pairs.reduce((s,p)=>s+p[0].views.trim.strict[name],0);
      if(group!=='quiet'&&name!=='original')m[name]=compare(pairs,'trim/original',pairs,k);
    }
  }
  return {key,source:run.digest,reference:before.run.digest,groups,paired,
    rod:summarize(rows.filter(p=>p[0].group==='rod'),'family'),
    mix:summarize(rows.filter(p=>p[0].group==='mix'),'family')};
}
if(import.meta.main)console.log(JSON.stringify(check(process.argv[2],process.argv[3])));
