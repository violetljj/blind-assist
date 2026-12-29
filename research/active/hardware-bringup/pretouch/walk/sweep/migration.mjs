// Targeted migration audit for the floating-point origin correction.
// Select entirely by acquisition geometry, never by detection outcome.
// This is optional for runs created after the origin was corrected.
import {join} from 'node:path';
import {readdirSync} from 'node:fs';
import {open,read,json} from './pool.mjs';
import {course} from './stream.mjs';
import {sweep} from './evaluate.mjs';
import {context} from './run.mjs';
import {agreement,deltaCounts} from './precision.mjs';

function affected(item){
  const {cfg,poses}=course(item.scene);
  const h=cfg.height,offset=item.record.profile?.head?10:41;
  return item.record.frames.some((_,i)=>{
    const duck=poses[i*4].duck;
    return h-duck-offset!==h-offset-duck;
  });
}

export function migration(root,stage){
  const dir=join(root,'records',stage),dest=join(root,'results',stage);
  const source=open(dir);
  const jobs=[],rows={};
  for(const file of readdirSync(dest,{withFileTypes:true})){
    if(!file.isDirectory()||file.name==='body-pilot')continue;
    const tag=file.name,folder=join(dest,tag);
    const {view}=json(join(folder,'plan.json')).meta.design;
    if(view!=='body'&&(!Array.isArray(view)||!view.some(m=>m.includes('/'))))continue;
    const {manifest,run}=open(folder);
    if(manifest.meta.source!==source.run.digest)throw Error('Recording changed '+stage+'/'+tag);
    const stats={digest:run.digest,trials:0,scores:0,peakDrift:deltaCounts(),differences:[]};
    rows[tag]=stats;
    // Earlier speed pilots also normalized s in a different operation order.
    const all=tag==='travel'&&['four','headmid'].includes(stage);
    jobs.push({folder,stats,all,ctx:context(root,manifest.meta.design)});
  }
  for(let i=0;i<source.run.count;i++){
    const data=read(dir,i),flags=data.map(affected);
    for(const {folder,stats,ctx,all} of jobs){
      if(!all&&!flags.some(Boolean))continue;
      const stored=read(folder,i);
      for(const [j,item] of data.entries()){
        if(!all&&!flags[j])continue;
        const now=sweep(item,ctx),prior=stored[j];
        stats.trials++;stats.scores+=now.length;
        if(!agreement(now,prior,stats.peakDrift)){
          for(const [k,row] of now.entries()){
            const saved=prior[k];
            if(agreement([row],[saved],deltaCounts()))continue;
            const changes={};
            for(const key of new Set([...Object.keys(row),...Object.keys(saved)]))
              if(!Object.is(row[key],saved[key]))changes[key]=[saved[key],row[key]];
            stats.differences.push({i,j,k,name:row.name,mode:row.mode,changes});
          }
        }
      }
    }
  }
  return {stage,source:source.run.digest,rows};
}

if(import.meta.main){
  const [root,...stages]=process.argv.slice(2);
  console.log(JSON.stringify(stages.map(stage=>migration(root,stage))));
}
