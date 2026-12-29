// Independent recount and matched-case checks on the archived rows only.
import {readFileSync} from 'node:fs';
import {join} from 'node:path';
import assert from 'node:assert/strict';
import {layouts,pitches,groups,albedos} from './cases.mjs';
import {evaluate} from './batch.mjs';

const [grid,report]=process.argv.slice(2);
const summary=JSON.parse(readFileSync(join(report,'summary.json')));
const read=i=>readFileSync(join(grid,String(i).padStart(4,'0')+'.jsonl'),'utf8')
  .trim().split('\n').map(s=>JSON.parse(s));
const sums=layouts.map(()=>({n:0,timely:0,fp:0,late:0,silent:0}));
const pre=layouts.map(()=>({timely:0,alsoFalse:0}));
const jobs=[...groups()];
let recalc=0;
for(const [id,cond] of jobs.entries()){
  const rows=read(id);
  const sibling=cond.i===18?read(id+1):null;
  for(const [j,r] of rows.entries()){
    const k=layouts.indexOf(r.mount);
    const success=r.lead!==null&&r.lead>=.8-1e-8;
    const s=sums[k];
    if(r.hit){
      s.n++;
      if(success)s.timely++;
      else if(r.related===null)s.silent++;
      else s.late++;
    }else if(r.requests>0)s.fp++;
    if(sibling&&success){
      const neg=sibling[j];
      pre[k].timely++;
      assert.equal(r.first,neg.first);
      assert.ok(r.first<160/110);
      if(neg.requests)pre[k].alsoFalse++;
    }
  }
  // Recheck one fixed cell of every geometry on all three rigs in fresh order.
  if(id%50===0||id%50===21){
    const offset=(id%50===0?0:3*(pitches.length*albedos.length-1));
    for(const r of rows.slice(offset,offset+3)){
      assert.deepEqual(evaluate(r.i,r.mount,r.pitch,r.rho,r.ambient,r.seed),r);recalc++;
    }
  }
}
for(const [k,s] of sums.entries()){
  for(const f of Object.keys(s))assert.equal(s[f],summary.all[k][f]);
  assert.equal(pre[k].timely,pre[k].alsoFalse);
  assert.equal(pre[k].timely,summary.family[9][k].timely);
}
const points=pitches.flatMap(p=>summary.pitch[p].map(({timely,fp},k)=>({p,k,timely,fp})));
const frontier=points.filter(a=>!points.some(b=>b.fp<=a.fp&&b.timely>=a.timely&&
  (b.fp<a.fp||b.timely>a.timely)));
console.log(JSON.stringify({sums,pre,frontier,recalc},null,2));
