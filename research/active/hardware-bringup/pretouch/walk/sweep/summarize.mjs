// Study audit and aggregation; pairing is by geometry, light, motion and seed.
import {join} from 'node:path';
import {writeFileSync} from 'node:fs';
import {read,open} from './pool.mjs';
import {operatingModes} from './evaluate.mjs';

const ok=(yes,info)=>{if(!yes)throw Error(info)};
const timely=r=>r.outcome==='timely';
const silent=r=>r.related===null;
const fp=r=>r.first!==null;
const both=(x,y)=>timely(x)&&!fp(y);
const fields=['id','kind','offset','seed','ambient','rho','wearSeed','mode','family','group','name'];

function audit(r){
  const active=r.peak>=.45,hit=r.hit!==null;
  ok((r.id%2===0)===hit&&r.positive===hit,'truth');
  ok((r.first!==null)===active,'first threshold');
  ok(timely(r)===(r.earlyPeak>=.45),'early threshold');
  ok((r.lead===null)===(r.related===null),'lead');
  if(r.related!==null){
    ok(r.first!==null&&r.related>=r.first&&r.related<=r.stop+1e-8,'clock');
    ok(Math.abs(r.stop-r.related-r.lead)<1e-8,'lead time');
  }
  const expected=hit?r.related===null?active?'unmatched':'silent':r.lead>=.8-1e-8?'timely':'late'
    :active?'alert':'quiet';
  ok(expected===r.outcome,'outcome');
}
function pairStats(a,x,y){
  a.n++;a[x.outcome]++;a.fp+=+fp(y);
  a.both+=+both(x,y);a.first+=+(timely(x)&&x.first===x.related);
  a.held+=+(x.held>=.2-1e-8);a.half+=+(x.lead>=.5-1e-8);
  a.bursts+=x.bursts;a.seconds+=y.seconds;
  if(x.lead!==null)a.leads.push(x.lead);
}
function compare(d,x,y,u,v){
  d.gain+=+(!timely(x)&&timely(u));d.loss+=+(timely(x)&&!timely(u));
  d.rescue+=+(silent(x)&&!silent(u));d.miss+=+(!silent(x)&&silent(u));
  d.avoid+=+(fp(y)&&!fp(v));d.extra+=+(!fp(y)&&fp(v));
  d.newPair+=+(!both(x,y)&&both(u,v));d.lostPair+=+(both(x,y)&&!both(u,v));
}

function finish(a){
  a.leads.sort((x,y)=>x-y);
  const n=a.leads.length;
  a.median=n?(a.leads[(n-1)>>1]+a.leads[n>>1])/2:null;
  delete a.leads;
  return a;
}

function aggregate(m,key,fn){
  if(!m.has(key))m.set(key,fn());
  return m.get(key);
}

export function reduce(root,stage,name){
  const dir=join(root,'results',stage,name),{manifest,run}=open(dir);
  const {meta}=manifest;
  const {names}=meta;
  const source=open(join(root,'records',stage),false);
  ok(meta.source===source.run.digest,'recording changed');
  const sparse=names.length>40,nMethods=names.length;
  const rows=new Map(),changes=new Map(),seen=new Set();
  let count=0;
  for(let i=0;i<run.count;i++){
    const records=read(dir,i);
    ok(records.length%2===0,'split pair '+i);
    for(let j=0;j<records.length;j+=2){
      const a=records[j],b=records[j+1],x=a[0],y=b[0];
      const modes=operatingModes(x,meta.design.view);
      ok(a.length===modes.length*nMethods&&a.length===b.length,'missing method');
      const key=[x.id,x.kind,x.offset,x.seed,x.wearSeed,x.rho,x.ambient].join(':');
      ok(!seen.has(key),'duplicate condition');seen.add(key);
      count+=a.length+b.length;
      const strata=[['all','all']];
      if(!sparse){
        for(const field of ['group','family','ambient','rho','seed','offset']){
          if(stage!=='exam'&&!['family','group'].includes(field))continue;
          strata.push([field,x[field]]);
        }
        strata.push(['body',x.hit]);
      }
      for(let k=0;k<a.length;k++){
        const u=a[k],v=b[k];
        audit(u);audit(v);
        ok(u.name===names[k%nMethods]&&u.id===x.id&&v.id===x.id+1,'order');
        ok(u.stop===x.stop&&v.stop===y.stop,'contact window');
        const delay=Number(u.mode.match(/@(\d+)/)?.[1]??100)/1000;
        const delivered=stop=>Math.max(0,1+Math.floor(
          (Math.floor(stop*60+1e-8)/60-delay)*15+1e-8));
        ok(u.frames===delivered(u.stop)&&v.frames===delivered(v.stop),'delivery window');
        for(const f of fields.slice(1))ok(u[f]===v[f],'unmatched '+f);
        const {kind,mode,name:method}=u;
        ok(mode===modes[Math.floor(k/nMethods)],'wrong mode');
        for(const [field,value] of strata){
          const stat=aggregate(rows,[kind,mode,field,value,method].join('|'),()=>({
            kind,mode,field,value,method,n:0,timely:0,late:0,silent:0,unmatched:0,fp:0,
            both:0,first:0,held:0,half:0,bursts:0,seconds:0,leads:[]}));
          pairStats(stat,u,v);
        }
        if(!sparse){
          const index=k-k%nMethods;
          const baselines=new Set(['p1','vote','lanes']);
          if(method==='lanes')for(const alt of ['one','all','none'])baselines.add(alt);
          for(const name of baselines){
            const z=names.indexOf(name);
            if(z<0||name===method)continue;
            const d=aggregate(changes,[kind,mode,name,method].join('|'),()=>({
              kind,mode,from:name,to:method,gain:0,loss:0,avoid:0,extra:0,
              rescue:0,miss:0,newPair:0,lostPair:0}));
            compare(d,a[index+z],b[index+z],u,v);
          }
        }
      }
    }
  }
  ok(seen.size*2===meta.trials,'incomplete coverage');
  return {count,digest:run.digest,rows:Array.from(rows.values(),finish),changes:[...changes.values()]};
}

if(import.meta.main){
  const [root,stage,name]=process.argv.slice(2);
  const data=reduce(root,stage,name);
  const file=join(root,'results',stage,name,'summary.json');
  writeFileSync(file,JSON.stringify(data),{flag:'wx'});
  console.log(file,data.count,data.digest);
}
