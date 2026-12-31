// Short, read-only comparisons of the new draws. No receiver is run here.
import assert from 'node:assert/strict';
import {join} from 'node:path';
import {open,json,read} from '../sweep/pool.mjs';
import {partition} from './results.mjs';

const modes={
  'frames':['selected','rod',['trim','now','one','two','three','four','pooled','open']],
  'heads':['recheck','edge',['trim','tags~trim','fused~trim','imu~trim','both~trim',
    'ears~trim','outline~trim','outlineHard~trim','earsHard~trim','imuHard~trim']],
  'combined':['together',null,['trim','three','limited~trim','limited~three']],
  'motion':['together','edge',['trim','limited~trim','limited~three','poor~three','backup~three'],'family'],
  'speed':['together','cross',['trim','three','limited~three'],'speed'],
  'oracle':['diagnostic',null,['three','truth~three','future~three']]
};
const compact=v=>[v.n,v.timely,v.fp,v.lost,v.both,v.first,v.strict,
  v.points,v.head?.mae?.toFixed(2)??'-',v.head?.cut??'-'];
export function panel(root,mode='combined'){
  assert.ok(Object.hasOwn(modes,mode),'Use '+Object.keys(modes).join(', '));
  const [name,group,columns,split]=modes[mode];
  const dir=join(root,'fresh',name),{manifest,run}=open(dir,!!split);
  const source=open(join(root,'records','fresh'),false);
  assert.equal(manifest.meta.input,source.run.digest);
  let groups;
  if(!split){
    const saved=json(join(root,'fresh-'+name+'.json'));
    assert.equal(saved.digest,run.digest);
    assert.deepEqual(saved.meta,manifest.meta);
    groups=group?{[group]:saved.groups[group]}:saved.groups;
  }else{
    // All rows of these two groups occupy complete, ordered blocks.
    const from=group==='edge'?1728:2688,size=manifest.meta.size;
    const data=[];
    for(const [i,b] of manifest.meta.blocks.entries()){
      if(b*size<from||b*size>=from+576)continue;
      for(const pair of read(dir,i)){
        assert.equal(pair[0].group,group);
        assert.equal(pair[0].id,2*(from+data.length));
        data.push(pair);
      }
    }
    assert.equal(data.length,576);
    groups=partition(data,x=>split==='speed'?(x.speed<100?'<100':x.speed<135?'100-134':'>=135'):x.family);
  }
  const rows=[['group','policy','n','timely','fp','lost','both','first','strict','points','mae_cm','off_at_cut']];
  for(const [k,y] of Object.entries(groups))for(const c of columns){
    const v=compact(y[c]);
    if(k==='quiet')v.fill('-',3).fill('-',1,2);
    rows.push([k,c,...v]);
  }
  return rows;
}
if(import.meta.main){
  const [root,mode]=process.argv.slice(2);
  console.log(panel(root,mode).map(x=>x.join('\t')).join('\n'));
}
