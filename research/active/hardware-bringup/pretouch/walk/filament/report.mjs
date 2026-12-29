// Analysis only. Match complete paired geometry by its content and recording,
// keep an entire pair together on resampling. All times are seconds.
import {join} from 'node:path';
import {isDeepStrictEqual as equal} from 'node:util';
import {open,read} from '../sweep/pool.mjs';
import {random} from './gait.mjs';

const EPS=1e-8;
const check=(ok,msg)=>{if(!ok)throw Error(msg)};
export const metricNames=['n','timely','fp','lost','both','silent','first','held','echo','point','lead',
  'lead1','lead05','bursts','seconds','nuisance','remainingAfterFirst'];
export function measure(pair,v,name){
  const a=pair[0],b=pair.at(-1);
  const x=a.views[v],y=b.views[v];
  const u=x.alarms[name],w=y.alarms[name];
  const pos=!!a.positive,fp=+(w.first!==null);
  check(u&&w,'Missing score '+v+'/'+name);
  check(pos===(pair.length===2)&&!b.positive&&!!a.hit===pos&&!b.hit,'Pairing');
  const t=+(u.outcome==='timely');
  const prior=s=>+(pos&&s!==null&&a.stop-s>=.8-EPS);
  check(t===prior(u.related),'Lead threshold');
  check(fp===+(w.outcome==='alert'),'Wrong control');
  return [1,t,fp,+(pos&&u.related===null),t*(1-fp),+(pos&&u.first===null),
    +(t&&u.first===u.related),+(pos&&u.held>=.2-EPS),prior(x.echo),prior(x.point),
    pos?Math.min(1.5,u.lead??0):0,+(pos&&u.lead!==null&&u.lead>=1-EPS),
    +(pos&&u.lead!==null&&u.lead>=.5-EPS),w.bursts,w.seconds,+(pos&&u.first!==null&&u.firstId!=='target'),
    w.first===null?0:b.stop-w.first];
}

export const split=key=>{
  const [v,m,...r]=key.split('/');
  if(r.length||!m||!v)throw Error('Use view/method');
  return [v,m];
};
export function load(root,key,tag,verify=true){
  const dir=join(root,'scores',key,tag),records=join(root,'records',key);
  const {manifest,run}=open(dir,verify),input=open(records,false);
  check(manifest.meta.source===input.run.digest&&manifest.meta.key===key&&manifest.meta.tag===tag&&
    run.count===input.run.count,'Wrong source');
  const rows=Array.from({length:run.count},(_,i)=>read(dir,i)).flat();
  const ids=new Set(rows.map(a=>a[0].id));
  check(ids.size===rows.length&&rows.length===input.manifest.meta.n,'Incomplete scores');
  return {key,tag,rows,digest:run.digest,meta:manifest.meta};
}
function vals(arr){
  return Object.fromEntries(metricNames.map((m,i)=>[m,arr[i]]));
}
export function total(pairs,key){
  const [v,name]=split(key),s=metricNames.map(()=>0);
  for(const p of pairs)measure(p,v,name).forEach((a,i)=>s[i]+=a);
  return vals(s);
}
export function columns(pair){
  return Object.entries(pair[0].views).flatMap(([k,v])=>Object.keys(v.alarms).map(n=>k+'/'+n));
}
export function summarize(rows,field='group'){
  const out={};
  const by=Map.groupBy(rows,r=>r[0][field]);
  for(const [k,pairs] of by){
    const keys=columns(pairs[0]);
    out[k]=Object.fromEntries(keys.map(m=>[m,total(pairs,m)]));
  }
  return out;
}
function identity(record){
  return record.map(({id,seed,group,family,positive,hit,h,rho,speed,ambient,kind,gait,stop})=>
    [id,seed,group,family,positive,hit,h,rho,speed,ambient,kind,gait,stop]);
}
function ci(d,reps,seed){
  const r=random(seed),m=d[0].length,n=d.length;
  const spread=Array.from({length:m},()=>new Float64Array(reps));
  const v=new Float64Array(m);
  for(let i=0;i<reps;i++){
    v.fill(0);
    for(let j=0;j<n;j++){
      const a=d[Math.floor(n*r())];
      for(let z=0;z<m;z++)v[z]+=a[z];
    }
    for(let z=0;z<m;z++)spread[z][i]=v[z]*100/n;
  }
  return spread.map(a=>{
    a.sort();
    return [.025,.975].map(p=>a[Math.floor(p*(reps-1))]);
  });
}
export function compare(rowsA,keyA,rowsB,keyB,reps=4000){
  const a=split(keyA),b=split(keyB),all=new Map(rowsB.map(y=>[y[0].id,y]));
  check(rowsA.length>0&&rowsA.length===rowsB.length&&all.size===rowsA.length,'Unbalanced comparison');
  const plus=metricNames.map(()=>0),minus=metricNames.map(()=>0),diff=[],change=[];
  let earlier=0,later=0,lost=0,rescue=0;
  for(const x of rowsA){
    const y=all.get(x[0].id);
    check(y&&equal(identity(x),identity(y)),'Changed conditions '+x[0].id);
    const u=measure(x,...a),v=measure(y,...b);
    const delta=v.map((n,i)=>n-u[i]);
    for(const [i,val] of delta.entries()){if(val>0)plus[i]++;if(val<0)minus[i]++}
    diff.push(delta.slice(1,10));
    const s=x[0].views[a[0]].alarms[a[1]],t=y[0].views[b[0]].alarms[b[1]];
    if(x[0].positive&&s.related!==null&&t.related!==null){
      if(s.related>t.related+EPS)earlier++;
      if(s.related<t.related-EPS)later++;
      change.push(t.lead-s.lead);
    }else if(x[0].positive){lost+=+(s.related!==null);rescue+=+(t.related!==null)}
  }
  const common={n:change.length,earlier,later,lost,rescue,
    deltaMean:change.length?change.reduce((s,x)=>s+x,0)/change.length:null};
  const range=reps?ci(diff,reps,592147):null;
  return {a:total(rowsA,keyA),b:total(rowsB,keyB),plus:vals(plus),minus:vals(minus),common,
    range:reps?Object.fromEntries(metricNames.slice(1,10).map((k,i)=>[k,range[i]])):null};
}

if(import.meta.main){
  const [root,key,tag,field='group']=process.argv.slice(2);
  const {rows,digest}=load(root,key,tag);
  console.log(JSON.stringify({key,tag,digest,metrics:summarize(rows,field)}));
}
