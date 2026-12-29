// Read-only audit. Verify every stored block. On the fixed comparisons
// also rebuild summaries from per-trial scores and replay a paired example
// using the current code. A run's HEAD is context; sources in plan.json are
// the file identities even if the original working tree was not clean.
import {readdirSync,existsSync} from 'node:fs';
import {join} from 'node:path';
import {isDeepStrictEqual as equal} from 'node:util';
import {open,read,hash,json} from './pool.mjs';
import {reduce} from './summarize.mjs';
import {context} from './run.mjs';
import {sweep} from './evaluate.mjs';
import {expected} from './choices.mjs';
import {capture} from './stream.mjs';
import {agreement,deltaCounts} from './precision.mjs';

const folders=dir=>existsSync(dir)?readdirSync(dir,{withFileTypes:true})
  .filter(f=>f.isDirectory()).map(f=>f.name).sort():[];
const check=(ok,message)=>{if(!ok)throw Error(message)};
const profile=({run,manifest})=>({
  digest:run.digest,plan:run.key,head:run.head,sources:hash(JSON.stringify(manifest.sources)),
  jobs:run.jobs,wallMs:run.wallMs,computed:run.computed,count:run.count
});

export function auditStudy(root,stages=[],{samples=true}={}){
  const all=folders(join(root,'records'));
  const audit={platform:process.version,stages:{},trials:0,scores:0,excluded:[],fits:{}};
  for(const [name,digest] of Object.entries(expected)){
    const file=join(root,'models',name+'.json');
    if(!existsSync(file))continue;
    const meta=json(join(root,'models',name+'.meta.json'));
    check(meta.sha256===digest&&digest===hash(JSON.stringify(json(file))),'Modified '+name);
    audit.fits[name]={sha256:digest,n:meta.n,source:meta.source};
  }
  for(const stage of (stages.length?stages:all)){
    check(all.includes(stage)&&!(stage in audit.stages),'Unknown/duplicate '+stage);
    const source=join(root,'records',stage),results=join(root,'results',stage);
    const raw=open(source),meta=raw.manifest.meta;
    check(meta.stage===stage&&raw.run.count===Math.ceil(meta.trials/meta.size),'Incorrect count '+stage);
    const record={...profile(raw),trials:meta.trials,design:meta.design,runs:{}};
    audit.stages[stage]=record;audit.trials+=meta.trials;
    const index=Math.floor(raw.run.count/2),part=read(source,index);
    if(samples){
      for(const {scene,record:sensor} of part.slice(0,2)){
        const rebuilt=capture(scene,sensor.unit,!!meta.dual,meta.profile);
        check(equal(sensor,rebuilt),'New capture mismatch '+stage);
      }
      record.captureChecked=2;
    }
    for(const tag of folders(results)){
      const id=stage+'/'+tag,folder=join(results,tag),dataset=open(folder);
      const m=dataset.manifest.meta;
      check(m.source===raw.run.digest&&m.trials===meta.trials&&m.name===tag&&m.stage===stage&&
        dataset.run.count===raw.run.count,'Mismatched source '+id);
      const stored=json(join(folder,'summary.json'));
      check(stored.digest===dataset.run.digest,'Changed digest '+id);
      const row={...profile(dataset),scores:stored.count};
      record.runs[tag]=row;
      if(id==='lab/body-pilot'){
        row.invalid=true;audit.excluded.push(id);continue;
      }
      audit.scores+=stored.count;
      const fixed=['exam','stress','field','head','shoulder'].includes(stage);
      if(!fixed)continue;
      check(equal(JSON.parse(JSON.stringify(reduce(root,stage,tag))),stored),'Changed summary '+id);
      row.rescored=true;
      if(samples){
        const ctx=context(root,m.design),saved=read(folder,index);
        check(equal(m.sources,ctx.branches.map(b=>b.sha256)),'Changed model '+id);
        row.peakDrift=deltaCounts();
        for(const [i,item] of part.slice(0,2).entries()){
          const current=sweep(item,ctx);
          check(agreement(current,saved[i],row.peakDrift),'Replay mismatch '+id+' '+i);
        }
        row.pair=index*meta.size/2;
      }
    }
  }
  return audit;
}

if(import.meta.main){
  const [root,...stages]=process.argv.slice(2);
  const data=auditStudy(root,stages.filter(k=>!k.startsWith('--')),{samples:!stages.includes('--blocks-only')});
  console.log(JSON.stringify(data));
}
