// Replay only. Read the original field records/labels, never retune base.
import {join} from 'node:path';
import {open,read} from '../sweep/pool.mjs';
import {replay} from '../sweep/evaluate.mjs';
import {primary,expected} from '../sweep/choices.mjs';
import {context} from '../sweep/run.mjs';
import {predictor} from '../sweep/online.mjs';
import {worldPolicies} from '../sweep/blind-body.mjs';
import {score} from '../occupancy/harness.mjs';
import {agreement,deltaCounts} from '../sweep/precision.mjs';
import {thin} from './thin.mjs';
import {thinSignal} from './thin-signal.mjs';
import {condition} from '../sweep/condition.mjs';

const alternatives=['guarded','single','bare'];
function replayOne(item,db){
  const obs=replay(item.scene,item.record,primary,true);
  let raw,published;
  const set={liveD:cfg=>{
    const base=predictor(cfg,db);
    return (p,f)=>{
      published=p;
      return raw=base(p,f);
    };
  }};
  for(const variant of alternatives)set[variant]=cfg=>{
    const patch=thin(cfg,{variant});
    return (p,f)=>{
      if(published!==p)throw Error('Expected base step');
      const v=patch(p,f,raw);
      if(Math.max(raw.left,raw.right)>=.45&&raw!==v)throw Error('Changed base');
      return v;
    };
  };
  for(const variant of ['signal','gain'])set[variant]=cfg=>{
    const patch=thinSignal(cfg);
    return (p,f)=>{
      const input=f&&variant==='gain'?
        condition({ticks:[{p,f}]},item.record,['gain']).ticks[0].f:f;
      return patch(p,input,raw);
    };
  };
  return score(obs,worldPolicies(obs,set));
}
function add(row,a,b,x,y){
  const t=a.outcome==='timely',fp=b.first!==null;
  row.n++;
  row.timely+=+t;
  row.fp+=+fp;
  row.lost+=+(a.related===null);
  row.both+=+(t&&!fp);
  row.first+=+(t&&a.related===a.first);
  row.held+=+(a.held>=.2-1e-8);
  row.seconds+=b.seconds;
  if(a.related!==null&&x.related!==null&&a.related<x.related){
    row.earlier++;
    row.advance+=x.related-a.related;
  }
  if(a.first!==null&&a.first!==a.related&&(x.first===null||a.first<x.first))row.wrongFirst++;
  if(x.related!==null&&(a.related===null||a.related>x.related)||y.first!==null&&(b.first===null||b.first>y.first))
    throw Error('Delayed baseline');
}
function blank(){
  return {n:0,timely:0,fp:0,lost:0,both:0,first:0,held:0,seconds:0,earlier:0,advance:0,wrongFirst:0};
}
export function development(root){
  const source=join(root,'records','field'),folder=join(root,'results','field','deploy');
  const raw=open(source),result=open(folder);
  if(result.manifest.meta.source!==raw.run.digest)throw Error('Wrong source');
  const {branches}=context(root,{base:[],branches:[{name:'db',sha:expected.db,config:{}}]});
  const summary={},drift=deltaCounts(),changes=[];
  let scores=0;
  for(let i=0;i<raw.run.count;i++){
    const items=read(source,i),saved=read(folder,i);
    const rows=items.map((item,j)=>{
      const out=replayOne(item,branches[0].model);
      const fixed=saved[j].filter(r=>r.name==='liveD'&&r.mode===primary);
      if(!agreement([out[0]],fixed,drift))throw Error('Changed base');
      scores+=out.length;
      return out;
    });
    for(let j=0;j<rows.length;j+=2){
      const yes=rows[j],no=rows[j+1];
      if(!yes[0].positive||no[0].positive||yes[0].id+1!==no[0].id)throw Error('Missing pair');
      for(const [k,a] of yes.entries()){
        const b=no[k],x=yes[0],y=no[0];
        if(a.related!==x.related||a.first!==x.first||b.first!==y.first){
          changes.push({method:a.name,pair:(i*raw.manifest.meta.size+j)/2,id:a.id,
            family:a.family,kind:a.kind,rho:a.rho,earlier:a.related!==x.related,
            then:[x.lead,x.first,x.outcome,y.first],now:[a.lead,a.first,a.outcome,b.first]});
        }
      }
      // This historical family name does not guarantee a dark material.
      // Classify only after both traces have been judged, using the scheduled rho.
      const groups=['all',yes[0].family];
      if(yes[0].family==='细暗悬杆'){
        groups.push(yes[0].rho<=.12?'rod rho<=.12':'rod rho>.12');
        if(yes[0].rho<=.08)groups.push('rod rho<=.08');
      }
      for(const [k,a] of yes.entries())for(const group of groups){
        const bucket=summary[group]??={};
        add(bucket[a.name]??=blank(),a,no[k],yes[0],no[0]);
      }
    }
  }
  return {source:raw.run.digest,baseline:result.run.digest,scores,drift,summary,changes};
}
if(import.meta.main)console.log(JSON.stringify(development(process.argv[2])));
