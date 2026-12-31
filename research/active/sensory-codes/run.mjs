import assert from 'node:assert/strict';
import {mkdirSync,writeFileSync} from 'node:fs';
import {join} from 'node:path';
import {setPriority,constants} from 'node:os';
import {bodies,grid,sample,poses,encoder,reward,play} from './world.mjs';
import {laboratory,evolve,manual} from './learn.mjs';

export function weigh(send,users,doors,people=bodies,{noise=0,perm,trace}={}){
  let count=0,pass=0,gain=0,duck=0,shift=0;
  const gains=people.map(()=>0);
  const flips=Array.from({length:noise?16:1},(_,mask)=>{
    let p=1;
    for(let i=0;i<4;i++)p*=mask&(1<<i)?noise:1-noise;
    return p;
  });
  for(let i=0;i<doors.length;i++){
    const door=doors[i];
    for(const [j,body] of people.entries()){
      for(const [mask,w] of flips.entries()){
        const trial=play(send,users[j],door,mask,perm);
        const pose=poses[trial.id],v=reward(door,body,pose);
        if(trace)trace.push([i,j,trial.a,trial.k,trial.b,trial.id,v]);
        count+=w;if(v)pass+=w;
        gain+=w*v;gains[j]+=w*v;duck+=w*pose[1];shift+=w*Math.abs(pose[0]);
      }
    }
  }
  const n=doors.length*people.length;
  assert.ok(Math.abs(count-n)<1e-6);
  return {n,pass,score:gain/n,duck:duck/n,shift:shift/n,byBody:gains.map(g=>g/doors.length)};
}

function ideal(doors,people){
  const best=doors.flatMap(d=>people.map(b=>Math.max(...poses.map(p=>reward(d,b,p)))));
  return {n:best.length,pass:best.filter(Boolean).length,score:best.reduce((s,x)=>s+x,0)/best.length};
}

function perms(arr){
  if(!arr.length)return [[]];
  return arr.flatMap(n=>perms(arr.filter(k=>k!==n)).map(t=>[n,...t]));
}

function run(out){
  mkdirSync(out); // never overwrite a previous study
  setPriority(0,constants.priority.PRIORITY_BELOW_NORMAL);
  const save=(file,data)=>writeFileSync(join(out,file+'.json'),JSON.stringify(data)+'\n',{flag:'wx'});
  const training=grid(),fit=laboratory(training,bodies),seeds=[117,218,319,420,521];
  const hand=manual(fit),nets=seeds.map(seed=>evolve(fit,seed));
  const top=nets.reduce((a,b)=>a.train>=b.train?a:b);
  const group={...hand,...Object.fromEntries(nets.map(x=>['net'+x.seed,x])),
    fixed:fit(top.design,'fixed'),one:fit(top.design,'one')};
  save('models',{group,winner:top.seed,seeds,bodies,training,poses,node:process.version});
  for(const m of Object.values(group)){
    assert.equal(weigh(encoder(m.design),m.users,training).score,m.train);
  }
  const evaluation=sample(660711,2000),narrow=sample(660711,2000,true);
  const people2=[[52,170],[44,178],[48,174]],refit=laboratory(training,people2);
  save('doors',{evaluation,narrow,people2});
  const result={winner:top.seed,metrics:{},ideal:ideal(evaluation,bodies),swap:[]};
  for(const [name,m] of Object.entries(group)){
    const send=encoder(m.design),fresh=refit(m.design,m.mode);
    const check=(ds,people,users,tag)=>{
      const rows=[];
      const summary=weigh(send,users,ds,people,{trace:rows});
      save(name+'-'+tag,rows);
      return summary;
    };
    result.metrics[name]={train:m.train,main:check(evaluation,bodies,m.users,'main'),
      narrow:check(narrow,bodies,m.users,'narrow'),fresh:check(evaluation,people2,fresh.users,'fresh'),
      noisy:weigh(send,m.users,evaluation,bodies,{noise:.05})};
    save(name+'-refit',fresh.users);
  }
  // Align alien symbols on training scores alone, never on the evaluation set.
  for(const s of nets)for(const u of nets){
    if(s===u)continue;
    const send=encoder(s.design);
    const options=perms([0,1,2,3]).map(perm=>({perm,
      train:weigh(send,u.users,training,bodies,{perm}).score}));
    options.sort((a,b)=>b.train-a.train);
    const {perm,train}=options[0];
    result.swap.push({encoder:s.seed,user:u.seed,raw:weigh(send,u.users,evaluation),
      perm,train,aligned:weigh(send,u.users,evaluation,bodies,{perm})});
  }
  result.peakKiB=process.resourceUsage().maxRSS;
  save('scores',result);
  const fmt=x=>Number(x.toFixed(2));
  console.table(Object.entries(result.metrics).map(([name,m])=>({name,train:fmt(m.train),pass:m.main.pass,
    score:fmt(m.main.score),lower:fmt(m.main.duck),shift:fmt(m.main.shift),
    narrow:fmt(m.narrow.score),fresh:fmt(m.fresh.score),noisy:fmt(m.noisy.score)})));
  console.log('training winner',top.seed,'ideal',result.ideal,'peak KiB',result.peakKiB);
}

if(import.meta.main)run(process.argv[2]);
