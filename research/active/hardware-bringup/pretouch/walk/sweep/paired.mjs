// Paired changes and geometry-cluster bootstrap. Only paired comparisons
// within a single replay batch; clock ticks and lighting loops are not iid.
import {join} from 'node:path';
import {open,read} from './pool.mjs';

export const metrics=['timely','fp','both','lost','first','held'];
export function bits(x,y){
  if(!x.positive||y.positive||x.id+1!==y.id||x.name!==y.name||x.mode!==y.mode)
    throw Error('Pairing order');
  const t=x.outcome==='timely',f=y.first!==null;
  return [+t,+f,+(t&&!f),+(x.related===null),+(t&&x.first===x.related),+(x.held>=.2-1e-8)];
}
const zeros=()=>metrics.map(()=>0);
const label=(a,b)=>a+'>'+b;
const tally=()=>({n:0,positive:zeros(),negative:zeros()});
function update(bucket,a,b){
  bucket.n++;
  for(let i=0;i<metrics.length;i++){
    if(a[i]<b[i])bucket.positive[i]++;
    if(a[i]>b[i])bucket.negative[i]++;
  }
}
function describe({n,positive,negative}){
  return {n,...Object.fromEntries(metrics.map((m,i)=>[m,{up:positive[i],down:negative[i],
    net:positive[i]-negative[i]}]))};
}

export function comparison(){
  const total=tally(),byKind=new Map(),byFamily=new Map(),groups=new Map();
  function row(map,k){
    if(!map.has(k))map.set(k,tally());
    return map.get(k);
  }
  return {
    add(x,a,b){
      for(const t of [total,row(byKind,x.kind),row(byFamily,x.family),row(groups,x.id)])
        update(t,a,b);
    },
    summary(){
      const out=describe(total);
      const mapData=m=>Object.fromEntries([...m].map(([k,r])=>[k,describe(r)]));
      out.kind=mapData(byKind);out.family=mapData(byFamily);
      return {...out,geometries:[...groups.values()].map(describe)};
    }
  };
}

// 4,000 paired resamples with replacement. Same index vector for all methods.
// Require a balanced number of conditions within each geometry pair.
export function resample(rows,reps=4000,seed=801313){
  const count=rows.length,size=rows[0].n;
  let state=seed;
  const random=()=>{
    state=(Math.imul(state,1664525)+1013904223)>>>0;
    return state/4294967296;
  };
  if(rows.some(row=>row.n!==size))throw Error('Unequal replication');
  const out={};
  // One matrix of deltas per contrast, per geometry.
  const d=rows.map(row=>metrics.map(m=>row[m].net));
  const sums=metrics.map(()=>new Float64Array(reps));
  for(let i=0;i<reps;i++){
    for(let j=0;j<count;j++){
      const z=d[Math.floor(random()*count)];
      for(let k=0;k<metrics.length;k++)sums[k][i]+=z[k];
    }
  }
  for(const [k,m] of metrics.entries()){
    const a=sums[k].sort(),signs=[0,0,0];
    for(const r of rows)signs[1+Math.sign(r[m].net)]++;
    out[m]={signs,pp:[.025,.975].map(q=>a[Math.floor((reps-1)*q)]*100/(size*count))};
  }
  return {reps,count,size,seed,metrics:out};
}

export function changes(root,stage,tag='contest',bootstrap=true){
  const dir=join(root,'results',stage,tag),{manifest,run}=open(dir);
  const {names,design,trials}=manifest.meta;
  const rows=new Map(),seen=new Set();
  const record=(x,k,a,b)=>{
    if(!rows.has(k))rows.set(k,comparison());
    rows.get(k).add(x,a,b);
  };
  const controls=[...names.slice(1).map(name=>[names[0],name]),
    ['none','lanes'],['all','lanes'],['one','lanes'],['Daux','D'],['Dsolo','D'],
    ['Dlock','D'],['Qlock','Q'],['Qaux','Q'],['D','Q'],['R','D'],['lanes','D']];
  for(let i=0;i<run.count;i++){
    const block=read(dir,i);
    for(let j=0;j<block.length;j+=2){
      const [a,b]=[block[j],block[j+1]],x=a[0];
      const key=[x.id,x.kind,x.seed,x.rho,x.ambient,x.offset,x.wearSeed].join('|');
      if(seen.has(key))throw Error('Duplicated pair');
      seen.add(key);
      const m=names.length,values=a.map((r,k)=>bits(r,b[k]));
      if(design.view==='standard'){
        for(const [from,to] of controls){
          if(!names.includes(from)||!names.includes(to))continue;
          record(x,label(from,to),values[names.indexOf(from)],values[names.indexOf(to)]);
        }
        for(const name of ['Dlock','Qlock']){
          const z=names.indexOf(name);
          if(z<0)continue;
          for(const r of [a,b])if(r[0].first!==null&&
            (r[z].first===null||r[z].first>r[0].first))throw Error('Suppressed p1 first');
        }
      }else{
        // Use the first listed mode as reference. For the stronger-return
        // experiment it is the per-regime operating projection.
        const base=Array.isArray(design.view)?a[0].mode:'main';
        for(let k=m;k<a.length;k++){
          const to=Array.isArray(design.view)?a[k].mode:a[k].mode.slice(a[0].mode.length);
          record(x,a[k].name+':'+label(base,to),values[k%m],values[k]);
        }
      }
    }
  }
  if(seen.size*2!==trials)throw Error('Missing pairs');
  const out={};
  for(const [key,row] of rows){
    const {geometries,...counts}=row.summary();
    if(counts.n!==seen.size)throw Error('Missing '+key);
    if(bootstrap)counts.bootstrap=resample(geometries);
    out[key]=counts;
  }
  return {stage,tag,digest:run.digest,metrics,comparisons:out};
}

if(import.meta.main){
  const [root,stage,tag]=process.argv.slice(2);
  console.log(JSON.stringify(changes(root,stage,tag,!process.argv.includes('--counts'))));
}
