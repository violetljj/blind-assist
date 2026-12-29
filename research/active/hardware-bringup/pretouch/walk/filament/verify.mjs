// Read-only verification. No new optical route is rendered here. Digest
// every stored block, reconstruct the paired designs, compare the base
// decision across views and replay deterministic samples through both APIs.
import {join} from 'node:path';
import {readdirSync,existsSync} from 'node:fs';
import assert from 'node:assert/strict';
import {open,hash,read,versions} from '../sweep/pool.mjs';
import {expected} from '../sweep/choices.mjs';
import {files as optical,size} from './capture.mjs';
import {files as scorers,loadModel,inspect,protocol} from './scores.mjs';
import {parity} from './parity.mjs';
import {plan,count} from './trial.mjs';
import {cases} from './cases.mjs';
import {identify} from './profiles.mjs';
import {measure} from './report.mjs';

function additive(row){
  const m=row.views.main.alarms;
  let checks=0;
  for(const [name,after] of Object.entries(m)){
    if(!name.includes('.'))continue;
    const base=m[name.includes('~')?name.split('~')[0]:'D'];
    for(const key of ['first','related']){
      if(base[key]!==null)assert.ok(after[key]!==null&&after[key]<=base[key]);
    }
    assert.ok(after.seconds>=base.seconds-1e-7);
    checks++;
  }
  return checks;
}
function summary(run){
  const {head,wallMs,count,digest,jobs}=run;
  return {head,wallMs,count,digest,jobs};
}
function keyOf(entry){
  const {records,...rest}=entry;
  return hash(JSON.stringify(rest));
}
const completed=dir=>existsSync(join(dir,'run.json'));
function list(dir){return readdirSync(dir,{withFileTypes:true}).filter(v=>v.isDirectory()).map(v=>v.name).sort()}
export function pilots(root){
  const dir=join(root,'records');
  const out={records:0,forward:0,fold:0,scored:0,jobs:0,blocks:0,proof:{}};
  for(const key of list(dir).filter(k=>k.startsWith('pilot-'))){
    const {manifest,run}=open(join(dir,key));
    out.records++;out.forward+=manifest.meta.trials;out.blocks+=run.count;
    out.proof[key]=summary(run);
    const scores=join(root,'scores',key);
    if(!existsSync(scores))continue;
    for(const tag of list(scores)){
      const {manifest:m,run:r}=open(join(scores,tag));
      assert.equal(m.meta.source,run.digest);
      assert.equal(m.meta.db,expected.db);
      if(tag==='fold'||tag==='twin')out.fold+=m.meta.trials;
      out.jobs++;out.scored+=m.meta.trials;out.blocks+=r.count;
      out.proof[key+'/'+tag]=summary(r);
    }
  }
  return out;
}
export function verify(root,keys=plan){
  const model=loadModel(join(root,'..','sweep-20261230'));
  const capture=versions(['pool',...optical]),analysis=versions(['pool',...scorers]);
  const designs=new Map(),out={records:0,forward:0,scored:0,decisions:0,jobs:0,
    blocks:0,replayed:0,ticks:0,extraTicks:0,nonVeto:0,wallMs:0,proof:{}};
  for(const {key,tags,trials} of keys){
    const {groups,batch,scope,opt}=identify(key);
    if(!designs.has(scope)){
      const deck=cases(batch,groups);
      designs.set(scope,{digest:hash(JSON.stringify(deck)),ids:deck.map(keyOf)});
    }
    const {digest,ids}=designs.get(scope);
    const path=join(root,'records',key),{manifest,run}=open(path);
    assert.deepEqual(manifest.sources,capture);
    assert.deepEqual(manifest.meta,{key,groups,opt,size,trials,n:ids.length,design:digest});
    const proof=out.proof[key]={...summary(run),design:digest,tags:{}};
    const mark=[];
    const example=read(path,Math.floor(run.count/3))[0];
    let n=0;
    for(let i=0;i<run.count;i++)for(const row of read(path,i)){
      assert.equal(keyOf(row),ids[mark.length]);
      // Scores carry a pair key (the first raw scene ID) on both rows.
      // Verify the two separate source scene IDs as well as the row polarity.
      row.scenes.forEach((s,k)=>assert.equal(s.id,row.id*2+k));
      mark.push(row.scenes.map(s=>[row.scenes[0].id,s.positive]));n+=row.records.length;
    }
    assert.equal(n,trials);assert.equal(mark.length,ids.length);
    out.records++;out.forward+=n;out.blocks+=run.count;out.wallMs+=run.wallMs;
    const canonical=[];
    for(const tag of tags){
      const dir=join(root,'scores',key,tag),{manifest:m,run:r}=open(dir);
      const design=protocol(tag,opt);
      assert.deepEqual(m.sources,analysis);
      assert.deepEqual(m.meta,{key,tag,opt,design,trials,db:expected.db,source:run.digest});
      assert.equal(r.count,run.count);
      proof.tags[tag]=summary(r);
      let j=0;
      for(let i=0;i<r.count;i++){
        const group=read(dir,i);
        if(i===Math.floor(r.count/3)){
          const replay=inspect(example,{opt,model,design});
          assert.deepEqual(replay,group[0]);
          out.replayed+=replay.length;
        }
        for(const pair of group){
          assert.deepEqual(pair.map(a=>[a.id,a.positive]),mark[j]);
          measure(pair,'main','D');
          if(tag!=='lag'){
            const stamp=JSON.stringify(pair.map(v=>v.views.main.alarms.D));
            canonical[j]??=stamp;assert.equal(stamp,canonical[j]);
          }
          for(const row of pair){
            out.nonVeto+=additive(row);
            for(const view of Object.values(row.views))out.decisions+=Object.keys(view.alarms).length;
          }
          j++;
        }
      }
      assert.equal(j,ids.length);
      out.jobs++;out.scored+=trials;out.blocks+=r.count;out.wallMs+=r.wallMs;
    }
    if(tags.includes('port')&&!opt.mount){
      for(let i=0;i<example.scenes.length;i++)for(const shift of tags.includes('joint')?[false,true]:[false]){
        const r=parity(example,i,opt,model,shift);
        out.ticks+=r.checks;out.extraTicks+=r.added;
      }
    }
  }
  if(keys===plan)assert.equal(out.forward,count);
  return out;
}

if(import.meta.main){
  const [root,what='all']=process.argv.slice(2);
  if(!root)throw Error('Expected work directory');
  if(what==='pilot')console.log(JSON.stringify(pilots(root)));
  else if(what!=='all'){
    const selected=plan.filter(k=>what==='ready'?k.tags.every(t=>completed(join(root,'scores',k.key,t))):k.key===what);
    if(!selected.length)throw Error('No full job selected');
    console.log(JSON.stringify(verify(root,selected)));
  }else{
    const pilot=pilots(root),main=verify(root);
    const trajectories=pilot.forward+pilot.fold+main.forward;
    assert.ok(trajectories<=156000);
    console.log(JSON.stringify({trajectories,pilot,main}));
  }
}
