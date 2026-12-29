// Post hoc, no tuning: why did confirm -> refine lose timeliness at +6°?
// Re-evaluate just the regressions, assert exact archive parity, and record
// what each method believed at the first timely warning by confirm.
import {join} from 'node:path';
import {readFileSync} from 'node:fs';
import {deepStrictEqual} from 'node:assert';
import {evaluate} from './experiment.mjs';

const dir=process.argv[2];
const {units}=JSON.parse(readFileSync(join(dir,'manifest.json')));
const cfg={mount:'chest',res:8,mode:'fixed',pitch:6,split:0,lattice:32};
const matches=r=>Object.keys(cfg).every(k=>r[k]===cfg[k]);
for(const [i,unit] of units.entries()){
  if(unit.kind!=='main'||unit.id%2)continue;
  const records=readFileSync(join(dir,String(i).padStart(4,'0')+'.jsonl'),'utf8')
    .trim().split('\n').map(s=>JSON.parse(s)).filter(matches);
  const a=records.find(r=>r.model==='confirm'),b=records.find(r=>r.model==='refine');
  if(a.fold!=='check'||a.outcome!=='timely'||b.outcome!=='late')continue;
  const at={};
  const replay=evaluate(unit,cfg,(model,p,frame,v)=>{
    if(p.t===a.related&&['confirm','refine'].includes(model))
      at[model]={pressure:Math.max(v.left,v.right),source:v.source,captured:v.captured,part:v.part};
  });
  deepStrictEqual(JSON.parse(JSON.stringify(replay)),records);
  deepStrictEqual(a.seen,b.seen);
  console.log(JSON.stringify({block:i,...unit,family:a.family,t:a.related,at,
    before:a.lead,after:b.lead,better:b.err<a.err,moreGood:b.good>a.good}));
}
