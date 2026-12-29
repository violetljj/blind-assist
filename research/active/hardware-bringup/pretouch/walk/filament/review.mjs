// Independent paired analyses. Recompute all counts and intervals without
// preparing sensor packets. Use verify.mjs first for a full integrity audit.
import {load,compare,columns,total} from './report.mjs';
import {plan} from './trial.mjs';
import {existsSync} from 'node:fs';
import {join} from 'node:path';
const average=a=>a.length?a.reduce((s,x)=>s+x,0)/a.length:null;
const quantile=(a,p)=>a.length?a.slice().sort((a,b)=>a-b)[Math.floor((a.length-1)*p)]:null;
const EPS=1e-8;
const pace=v=>v.speed<100?'slow':v.speed<135?'middle':'fast';
function rowStats(rows,k){
  const [view,name]=k.split('/');
  const v=total(rows,k),cm=[],seconds=[];
  let near=0,far=0,equal=0;
  for(const [r] of rows){
    const q=r.views[view].alarms[name];
    if(!r.positive)continue;
    const lead=q.lead??0,d=lead*r.speed;
    seconds.push(lead);cm.push(d);
    if(d>=100-EPS)near++;
    if(d>=150-EPS)far++;
    if(lead>=.8-EPS&&q.held>=.2-EPS&&q.first===q.related)equal++;
  }
  // held is the longest correct run that STARTS early enough, not
  // necessarily the first run. A first-run check needs the tick stream.
  return {...v,at100:near,at150:far,firstAndAnyHold:equal,
    median:quantile(seconds,.5),medianCm:quantile(cm,.5)};
}
const grouped=(r,fn)=>Object.fromEntries(Map.groupBy(r,p=>fn(p[0])));
function detail(rows,methods){
  return Object.fromEntries(methods.map(m=>[m,rowStats(rows,m)]));
}
export function slices(rows,methods){
  const positive=rows[0][0].positive,keys={family:r=>r.family,ambient:r=>r.ambient,kind:r=>r.kind};
  const group=rows[0][0].group;
  if(positive)keys.speed=pace;
  if(group==='rod'||group==='wire'){
    keys.h=r=>r.h;
    keys.rho=r=>r.rho;
    keys.grid=r=>r.h+'/'+r.rho;
    keys.lightBySpeed=r=>r.ambient+'/'+pace(r);
    keys.speedRho=r=>pace(r)+'/'+r.rho;
    keys.widthLight=r=>r.h+'/'+r.ambient;
    keys.shapeLight=r=>r.family+'/'+r.ambient;
  }
  if(group==='edge')keys.gait=r=>r.gait;
  const out={};
  for(const [name,fn] of Object.entries(keys)){
    out[name]=Object.fromEntries(Object.entries(grouped(rows,fn)).map(([v,r])=>[v,detail(r,methods)]));
  }
  return out;
}

export function quality(pairs){
  const data=pairs.map(a=>a[0].quality);
  if(!data[0])return null;
  const out={};
  for(const name of Object.keys(data[0])){
    // The frozen raw records store cm and timing for the middle/bin
    // transforms but omit their validity masks. Both transform exactly
    // the same accepted two-dot packet stream (see marker.locate).
    const r=data.map(v=>{
      if(name!=='middle'&&name!=='bin')return v[name];
      if(v.dots?.n!==v[name].n)throw Error('Missing shared camera mask');
      return {...v[name],seen:v.dots.seen,available:v.dots.available};
    });
    const sum=k=>r.reduce((s,v)=>s+v[k],0),n=sum('n');
    const at=r.map(v=>Math.abs(v.before));
    out[name]={ticks:n,available:sum('seen')/n,average:sum('sum')/n,above3:sum('bad')/n,
      correctSide:sum('cross')?sum('sign')/sum('cross'):null,
      atDeadline:{n:r.length,available:sum('available'),average:average(at),
        median:quantile(at,.5),p90:quantile(at,.9),above3:at.filter(v=>v>3).length}};
  }
  return out;
}

export function changes(a,m,b,n,reps=4000){
  const p=compare(a,m,b,n,reps);
  const [v1,k1]=m.split('/'),[v2,k2]=n.split('/');
  const dt=[],ds=[],positive=[],cm=[];
  let complete=0,paid=0;
  for(let j=0;j<a.length;j++){
    const [x]=a[j],[y]=b[j];
    if(x.id!==y.id)throw Error('Order changed');
    if(!x.positive)continue;
    const q=x.views[v1].alarms[k1],r=y.views[v2].alarms[k2];
    const d=(r.lead??0)-(q.lead??0);
    if(q.related!==null&&r.related!==null){
      dt.push(d);ds.push(d*x.speed);
      if(d>EPS){positive.push(d);cm.push(d*x.speed)}
    }
    if(q.outcome!=='timely'&&r.outcome==='timely'){
      const before=a[j][1].views[v1].alarms[k1].first;
      const after=b[j][1].views[v2].alarms[k2].first;
      complete+=+(after===null);paid+=+(before===null&&after!==null);
    }
  }
  return {...p,detail:{sharedMedian:quantile(dt,.5),sharedMeanCm:average(ds),
    earlierMedian:quantile(positive,.5),earlierMedianCm:quantile(cm,.5),complete,paid}};
}

const arc='all-far.arc.tile',base='all-far.base.tile',D='main/D',win='main/window.centre';
export const comparisons=[
  [base,'port',D,arc,'port',D],[base,'port',D,arc,'port',win],
  [base,'port',win,arc,'port',win],[arc,'port',D,arc,'port',win],
  [arc,'port',D,arc,'port','main/near.within'],
  [arc,'port',D,arc,'core','main/ratio'],[arc,'port',win,arc,'port','main/local.centre'],
  [arc,'port',win,'all-far.mid.tile','port',win],
  [arc,'port',win,'all-far.track.tile','port',win],
  [arc,'port',win,arc,'lag',win],[arc,'port',win,arc,'pressure','main/harsh.centre'],
  ...['paired/D','main/paired.centre'].map(m=>[arc,'port',D,arc,'status',m]),
  ...['window/D','low/D'].map(m=>[arc,'port',D,arc,'screen',m]),
  ...['dots','fused','angle','delta','truth','bin','hardImu','hardDots','middle'].map(
    m=>[arc,'port',D,arc,'heads','main/'+m]),
  ...['dots','fused','truth'].map(m=>[arc,'port',win,arc,'joint','main/'+m+'~window.centre']),
  ...['mixed','room','backlit'].map(m=>[arc,'port',win,arc,'vision','main/'+m+'~window.centre',['edge']]),
  ['all-reference.rigid','core',D,'all-reference.head','core',D],
  ['all-near.arc.tile','port',D,'all-near.arc.tile','port',win],
  ['all-reference.arc.tile','port',D,'all-reference.arc.tile','port',win],
  [arc,'port',win,'rod-far.audit.tile','port',win,['rod']],
  [arc,'port',win,'rod-far.bands.tile','port',win,['rod']],
  ['wire-far.audit.tile','port',D,'wire-far.audit.tile','port',win],
  ['wire-far.audit.tile','port',win,'wire-far.audit.tile','port','main/star.centre'],
  ['wire-far.audit.tile','port',win,'wire-far.flood.tile','port',win],
];

export function summary(root,only=null){
  const out={};
  for(const {key,tags} of plan)for(const tag of tags){
    const name=key.slice(5)+'/'+tag;
    if(only&&!only.includes(name))continue;
    const {rows,digest}=load(root,key,tag);
    const data=out[name]={digest};
    for(const [g,r] of Object.entries(grouped(rows,v=>v.group))){
      const labels=columns(r[0]),a=data[g]={metrics:detail(r,labels)};
      if(g==='edge'&&r[0][0].quality){
        a.quality=quality(r);
        a.when=Object.fromEntries(Object.entries(grouped(r,v=>v.family)).map(([k,x])=>[k,quality(x)]));
      }
      if(g==='rod'&&['port','core'].includes(tag)&&key.includes('-all-')||
         g==='wire'&&tag==='port'||
         g==='edge'&&key==='main-'+arc&&['vision','joint','heads','port'].includes(tag)||
         g==='mix'&&key==='main-'+arc&&['port','joint'].includes(tag)){
        const methods=labels.filter(m=>m===D||m===win||m==='main/star.centre'||m==='main/local.centre'||
          g==='edge'||g==='mix'&&['main/dots~window.centre','main/fused~window.centre'].includes(m));
        a.split=slices(r,methods);
      }
    }
  }
  return out;
}
export function paired(root,ready=false,reps=4000){
  const cache=new Map(),result=[];
  const get=(key,tag)=>{
    const name=key+'/'+tag;
    if(!cache.has(name)){
      if(cache.size>=5)cache.delete(cache.keys().next().value);
      cache.set(name,grouped(load(root,'main-'+key,tag).rows,v=>v.group));
    }
    return cache.get(name);
  };
  const has=(key,tag)=>existsSync(join(root,'scores','main-'+key,tag,'run.json'));
  for(const [p,q,m,x,y,n,groups] of comparisons){
    if(ready&&(!has(p,q)||!has(x,y)))continue;
    const a=get(p,q),b=get(x,y);
    const r={from:[p,q,m].join('/'),to:[x,y,n].join('/')};
    for(const k of groups??Object.keys(a))r[k]=changes(a[k],m,b[k],n,reps);
    result.push(r);
  }
  return result;
}

if(import.meta.main){
  const [root,mode='summary',...keys]=process.argv.slice(2);
  if(!root||!['summary','paired'].includes(mode))throw Error('Expected work root and summary or paired');
  console.log(JSON.stringify(mode==='paired'?paired(root,keys.includes('ready')):
    summary(root,keys.length?keys:null)));
}
