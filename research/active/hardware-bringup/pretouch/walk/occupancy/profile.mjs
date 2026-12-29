// Isolated host timing; never interpret this as latency on a wearable.
// Use one fixed observation per old trajectory, not the evaluation set.
import {readFileSync} from 'node:fs';
import {join} from 'node:path';
import {cpus} from 'node:os';
import {stream,tasks,policies} from './design.mjs';

const {control}=JSON.parse(readFileSync(join(process.argv[2],'selection.json')));
const all=policies(control);
const units=[...tasks('dev')].filter((u,i)=>i%12===2);
const records=units.map(stream);
function measure(factory){
  const samples=[];
  let sum=0;
  for(const record of records){
    const receive=factory(record.calibration);
    for(const {p,f} of record.ticks){
      const t=performance.now();
      const result=receive(p,f);
      samples.push(1000*(performance.now()-t));
      sum+=Math.max(result.left,result.right);
    }
  }
  samples.sort((a,b)=>a-b);
  const avg=samples.reduce((a,b)=>a+b)/samples.length;
  return {ticks:samples.length,meanUs:avg,p95Us:samples[Math.floor(samples.length*.95)],sum};
}
const results={};
for(const name of ['memory',control,'patch','volume','contour','vote']){
  measure(all[name]); // warm-up
  const runs=Array.from({length:3},()=>measure(all[name]));
  results[name]=runs.sort((a,b)=>a.meanUs-b.meanUs);
}
console.log(JSON.stringify({cpu:cpus()[0].model,node:process.version,records:records.length,results}));
