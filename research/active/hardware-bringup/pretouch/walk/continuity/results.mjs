import assert from 'node:assert/strict';
import {join} from 'node:path';
import {read,open,versions} from '../sweep/pool.mjs';
import {columns,compare,total} from '../filament/report.mjs';

export function load(root,source,name){
  const dir=join(root,source,name),{manifest,run}=open(dir);
  const {meta}=manifest;
  assert.equal(source,meta.source);
  assert.equal(name,meta.name);
  assert.deepEqual(versions(Object.keys(manifest.sources)),manifest.sources);
  const rows=[];
  for(let i=0;i<run.count;i++){
    const block=read(dir,i);
    assert.equal(block.length,meta.size);
    for(const [j,pair] of block.entries()){
      const id=2*(meta.blocks[i]*meta.size+j);
      assert.ok(pair.length===2||pair.length===1);
      for(const [side,x] of pair.entries()){
        assert.equal(x.id,id);
        assert.equal(x.positive,pair.length===2&&side===0);
        assert.equal(x.seed,pair[0].seed);
        assert.equal(x.group,pair[0].group);
      }
      rows.push(pair);
    }
  }
  assert.equal(run.count,meta.blocks.length);
  assert.equal(rows.length,new Set(rows.map(p=>p[0].id)).size);
  return {meta,digest:run.digest,rows};
}

function headStats(pairs,key){
  const stats={};
  for(const [a] of pairs){
    const d=a.diagnostics?.[key];
    if(!a.positive||!d)return null;
    for(const k of ['n','total','off','large','wrong','badOn','live']){
      stats[k]=(stats[k]??0)+d[k];
    }
    assert.ok(d.at!==null);
    stats.cut=(stats.cut??0)+Number(d.at>3);
  }
  return {...stats,mae:stats.total/stats.n};
}

export function summary(pairs){
  const res={};
  for(const path of columns(pairs[0])){
    const k=path.slice(4),branch=k.split('~').at(-1);
    const m=total(pairs,path);
    const head=k.includes('~')?k.split('~')[0]:'centre';
    const stats=headStats(pairs,head);
    let points=0,strict=0,borrowed=0,coherent=0;
    for(const [p] of pairs){
      if(!p.positive)continue;
      const timely=t=>t!==null&&t<=p.stop-.8+1e-8;
      const old=timely(p.views.run.point)||timely(p.points.trim);
      const add=timely(p.points[branch]);
      points+=+(old||add);
      strict+=+p.onset[k];
      borrowed+=+(!old&&add);
      coherent+=+(!old&&add&&p.views.run.alarms[k].outcome==='timely');
    }
    res[k]={...m,strict,points,borrowed,coherent,...(stats?{head:stats}:{})};
  }
  return res;
}

export function paired(rows,a,b,reps=4000){
  const {plus,minus,range,common}=compare(rows,'run/'+a,rows,'run/'+b,reps);
  const out={};
  for(const k of ['timely','fp','lost','both','first','held'])
    out[k]=[plus[k],minus[k],...(range?.[k]??[])];
  return {...out,common};
}

export const partition=(rows,fn)=>Object.fromEntries(Array.from(
  Map.groupBy(rows,([x])=>fn(x)),([k,group])=>[k,summary(group)]));

if(import.meta.main){
  const [root,source,name,group,from,to]=process.argv.slice(2);
  const {rows,meta,digest}=load(root,source,name);
  if(group){
    const subset=rows.filter(([x])=>x.group===group);
    assert.ok(subset.length);
    if(from&&to)console.log(JSON.stringify(paired(subset,from,to)));
    else console.log(JSON.stringify({total:summary(subset),families:partition(subset,x=>x.family),
      ambient:partition(subset,x=>x.ambient),speed:partition(subset,x=>x.speed<100?'slow':x.speed<135?'mid':'fast')}));
  }else console.log(JSON.stringify({meta,digest,groups:partition(rows,x=>x.group)}));
}
