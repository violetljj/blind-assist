// Small deterministic, binned logistic tree fit for the synthetic local
// occupancy task. No dependencies, no access to lab or exam observations.
import {writeFileSync,mkdirSync} from 'node:fs';
import {join} from 'node:path';
import {read,open,hash,versions} from './pool.mjs';
import {probability} from './trees.mjs';

function bins(column){
  const sorted=column.slice().sort(),cuts=[];
  for(let k=1;k<64;k++){
    const lo=sorted[Math.floor(k*sorted.length/64)];
    if(lo!==cuts.at(-1)&&lo<sorted.at(-1))cuts.push(lo);
  }
  const ids=Uint8Array.from(column,v=>{
    let i=0;
    while(i<cuts.length&&v>cuts[i])i++;
    return i;
  });
  return {cuts,ids};
}

// All split and leaf calculations are Newton steps on weighted log loss.
// Stable ordering, no randomized features. The model carries float32 cuts.
export function train(columns,y,w,{rounds=48,depth=4,rate=.16,minLeaf=60,lambda=5}={}){
  const n=y.length,features=columns.map(bins);
  const gain=new Float64Array(features.length),z=new Float64Array(n);
  const g=new Float64Array(n),h=new Float64Array(n),order=Uint32Array.from({length:n},(_,i)=>i);
  const sumG=new Float64Array(64),sumH=new Float64Array(64),count=new Uint32Array(64);
  const square=(a,b)=>a*a/(b+lambda);
  function grow(from,to,d){
    let G=0,H=0;
    for(let i=from;i<to;i++){G+=g[order[i]];H+=h[order[i]]}
    let best=0,at=-1,bound=0;
    if(d<depth&&to-from>=2*minLeaf){
      const parent=square(G,H);
      for(let j=0;j<features.length;j++){
        const {cuts,ids}=features[j];
        if(!cuts.length)continue;
        sumG.fill(0);sumH.fill(0);count.fill(0);
        for(let i=from;i<to;i++){
          const k=order[i],b=ids[k];sumG[b]+=g[k];sumH[b]+=h[k];count[b]++;
        }
        let left=0,A=0,B=0;
        for(let b=0;b<cuts.length;b++){
          left+=count[b];A+=sumG[b];B+=sumH[b];
          if(left<minLeaf||to-from-left<minLeaf)continue;
          const delta=square(A,B)+square(G-A,H-B)-parent;
          if(delta>best){best=delta;at=j;bound=b}
        }
      }
    }
    if(at===-1){
      const step=Math.fround(rate*G/(H+lambda));
      for(let i=from;i<to;i++)z[order[i]]+=step;
      return step;
    }
    gain[at]+=best;
    const {ids,cuts}=features[at];
    let mid=from;
    for(let i=from;i<to;i++){
      if(ids[order[i]]>bound)continue;
      const tmp=order[mid];order[mid++]=order[i];order[i]=tmp;
    }
    return [at,cuts[bound],grow(from,mid,d+1),grow(mid,to,d+1)];
  }
  const trees=[];
  for(let it=0;it<rounds;it++){
    for(let i=0;i<n;i++){
      const p=1/(1+Math.exp(-z[i]));
      g[i]=w[i]*(y[i]-p);h[i]=w[i]*p*(1-p);
    }
    trees.push(grow(0,n,0));
  }
  // Check that inference matches every fitted value, including bin edges.
  const record=[];
  for(let i=0;i<n;i++){
    for(let j=0;j<columns.length;j++)record[j]=columns[j][i];
    const out=probability(trees,record);
    if(Math.abs(out-1/(1+Math.exp(-z[i])))>1e-12)throw Error('Tree replay mismatch');
  }
  return {trees,gain:Array.from(gain)};
}

if(import.meta.main){
  const [root,variant='depth',name=variant,features='features',rounds='48',depth='4']=process.argv.slice(2);
  if(!['depth','quality'].includes(variant))throw Error('Unknown variant');
  const start=performance.now(),dir=join(root,features),{manifest,run}=open(dir);
  const {fields,extras,source}=manifest.meta;
  const fit=open(join(root,'records','fit'),false);
  if(fit.run.digest!==source||fit.manifest.meta.stage!=='fit')throw Error('Training source mismatch');
  const quality=variant==='quality',stride=2+fields.length+extras.length;
  const names=quality?[...fields,...extras]:fields;
  const parts=Array.from({length:run.count},(_,i)=>read(dir,i));
  const n=parts.reduce((a,p)=>a+p.length/stride,0);
  const y=new Uint8Array(n),w=new Float32Array(n);
  const columns=names.map(()=>new Float32Array(n));
  let idx=0;
  for(const p of parts)for(let i=0;i<p.length;i+=stride){
    y[idx]=p[i];w[idx]=p[i+1];
    for(let j=0;j<names.length;j++)columns[j][idx]=p[i+j+2];
    idx++;
  }
  if(idx!==n)throw Error('Invalid row count');
  const options={rounds:+rounds,depth:+depth};
  const {trees,gain}=train(columns,y,w,options);
  const edge=manifest.meta.options?.edge;
  const body=JSON.stringify({quality,names,trees,...(edge?{edge}:null)});
  const ranking=names.map((name,i)=>[name,Math.round(gain[i])]).sort((a,b)=>b[1]-a[1]);
  const summary={source:run.digest,inputs:versions(['learn','trees']),name,n,
    positive:y.reduce((a,b)=>a+b,0),options,sha256:hash(body),ms:performance.now()-start};
  const dest=join(root,'models');
  mkdirSync(dest,{recursive:true});
  writeFileSync(join(dest,name+'.json'),body,{flag:'wx'});
  writeFileSync(join(dest,name+'.meta.json'),JSON.stringify({...summary,ranking},null,1),{flag:'wx'});
  console.log(summary,ranking.slice(0,8));
}
