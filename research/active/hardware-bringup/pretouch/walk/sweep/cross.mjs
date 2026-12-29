// A matched comparison across acquisition profiles, mounts, policies or
// timing. Shorter, predeclared geometry prefixes only. Validate both inputs
// through scene, seed and stop time, not just array position.
import {join} from 'node:path';
import {isDeepStrictEqual} from 'node:util';
import {open,read} from './pool.mjs';
import {comparison,bits,resample,metrics} from './paired.mjs';

function group(){
  let n=0;
  const count=Object.fromEntries(metrics.map(k=>[k,0]));
  return {add(a){n++;for(const [i,k] of metrics.entries())count[k]+=a[i]},
    summary:()=>({n,...count})};
}
const details=()=>({change:comparison(),a:group(),b:group()});

function dataset(root,{stage,tag}){
  const folder=join(root,'results',stage,tag),source=join(root,'records',stage);
  const {run,manifest}=open(folder),raw=open(source);
  if(manifest.meta.source!==raw.run.digest||raw.run.count!==run.count)
    throw Error('Recording/result mismatch');
  return {folder,source,run,meta:manifest.meta,size:raw.manifest.meta.size};
}
function lookup(list,name,mode){
  const v=list.filter(x=>x.name===name&&(!mode||x.mode===mode));
  if(v.length!==1)throw Error('Missing or ambiguous '+name+':'+mode);
  return v[0];
}

export function cross(root,from,to,contrasts,{bootstrap=false}={}){
  const a=dataset(root,from);
  const b=from.stage===to.stage&&from.tag===to.tag?a:dataset(root,to);
  if(a.size!==b.size)throw Error('Mismatched block size');
  const n=Math.min(a.meta.trials,b.meta.trials)/2;
  const matrix=contrasts.map(()=>({all:details(),head:details(),other:details()}));
  let count=0;
  for(let i=0;i<Math.min(a.run.count,b.run.count);i++){
    const first=read(a.folder,i),second=a===b?first:read(b.folder,i);
    const x=read(a.source,i),y=a.source===b.source?x:read(b.source,i);
    if(x.length!==first.length||y.length!==second.length)throw Error('Missing records');
    for(let j=0;j<Math.min(x.length,y.length);j+=2){
      for(let k=j;k<=j+1;k++){
        if(!isDeepStrictEqual(x[k].scene,y[k].scene)||
           !isDeepStrictEqual(x[k].record.unit,y[k].record.unit))throw Error('Case mismatch');
      }
      count++;
      const aa=first[j],bb=second[j],aa0=first[j+1],bb0=second[j+1];
      for(const [k,{base,next=base,before,after=before}] of contrasts.entries()){
        const v=lookup(aa,base,before),w=lookup(bb,next,after);
        const t=lookup(aa0,base,before),u=lookup(bb0,next,after);
        if(v.stop!==w.stop||t.stop!==u.stop||v.hit!==w.hit||
            v.id!==w.id||v.id!==x[j].scene.id||v.kind!==w.kind||v.seed!==w.seed)
          throw Error('No common judge');
        const left=bits(v,t),right=bits(w,u);
        for(const item of [matrix[k].all,v.hit==='head'?matrix[k].head:matrix[k].other]){
          item.change.add(v,left,right);
          item.a.add(left);item.b.add(right);
        }
      }
    }
  }
  if(count!==n)throw Error('Wrong comparison denominator');
  const rows=matrix.map((item,i)=>{
    const out={...contrasts[i]};
    for(const [key,d] of Object.entries(item)){
      const {geometries,family,kind,...delta}=d.change.summary();
      if(bootstrap&&key==='all')delta.bootstrap=resample(geometries);
      out[key]={left:d.a.summary(),right:d.b.summary(),delta};
    }
    return out;
  });
  return {from,to,digests:[a.run.digest,b.run.digest],n,rows};
}

if(import.meta.main){
  const [root,str]=process.argv.slice(2);
  const {from,to,contrasts,bootstrap}=JSON.parse(str);
  console.log(JSON.stringify(cross(root,from,to,contrasts,{bootstrap})));
}
