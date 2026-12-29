// Verify the nominal identical-prefix pairs by direct equality, not just hashes.
import {join} from 'node:path';
import {readFileSync} from 'node:fs';
import {deepStrictEqual} from 'node:assert';
import {LEAD} from '../engine.mjs';
import {stream} from './design.mjs';

const dir=join(process.argv[2],'check');
const {units}=JSON.parse(readFileSync(join(dir,'manifest.json')));
const paths=new Map();
const key=({id,seed,error,ambient,rho})=>[id,seed,error,ambient,rho].join('/');
for(const [i,u] of units.entries()){
  if(u.error)continue;
  const raw=readFileSync(join(dir,String(i).padStart(4,'0')+'.jsonl'),'utf8');
  const first=JSON.parse(raw.slice(0,raw.indexOf('\n')));
  paths.set(key(u),{i,unit:u,hash:first.prefix});
}
const cases=[];
for(const {i,unit,hash} of paths.values()){
  if(unit.id%2)continue;
  const other=paths.get(key({...unit,id:unit.id+1}));
  if(hash!==other.hash)continue;
  const positive=stream(unit),negative=stream(other.unit);
  const left=positive.ticks.filter(({p})=>p.t<=positive.stop-LEAD+1e-8);
  const right=negative.ticks.filter(({p})=>p.t<=positive.stop-LEAD+1e-8);
  deepStrictEqual(positive.calibration,negative.calibration);
  deepStrictEqual(left,right);
  cases.push({block:i,clear:other.i,id:unit.id,rho:unit.rho,ambient:unit.ambient,
    frames:left.filter(({f})=>f).length,valid:left.filter(({f})=>f?.points.length).length});
}
console.log(JSON.stringify({count:cases.length,blank:cases.filter(r=>!r.valid).length,cases}));
