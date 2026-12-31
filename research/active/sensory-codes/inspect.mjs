// Replay saved decisions, or ask the trained pair about a particular door.
import {readFileSync} from 'node:fs';
import {join} from 'node:path';
import assert from 'node:assert/strict';
import {encoder,measure,readAt,play,reward,probes,poses,bodies,bits} from './world.mjs';
import {weigh} from './run.mjs';

const [where,center='8',height='175',width='61',name]=process.argv.slice(2);
const load=n=>JSON.parse(readFileSync(join(where,n+'.json'),'utf8'));
const {group,winner}=load('models'),{evaluation,narrow,people2}=load('doors');
const {metrics,swap}=load('scores');
const label=name??'net'+winner;
const model=group[label];
if(!model)throw Error('Choose '+Object.keys(group).join(', '));
const door=[center,height,width].map(Number);
if(!door.every(Number.isFinite)||door[2]<=0)throw Error('Expected center, lintel height and positive width (cm)');

for(const [key,m] of Object.entries(group)){
  const send=encoder(m.design);
  for(const [tag,doors,subjects,actors] of [
    ['main',evaluation,bodies,m.users],['narrow',narrow,bodies,m.users],
    ['fresh',evaluation,people2,load(key+'-refit')]
  ]){
    const trace=[];
    assert.deepEqual(weigh(send,actors,doors,subjects,{trace}),metrics[key][tag]);
    assert.deepEqual(trace,load(key+'-'+tag));
  }
  assert.deepEqual(weigh(send,m.users,evaluation,bodies,{noise:.05}),metrics[key].noisy);
}

const send=encoder(model.design);
console.log('Pair',label,'center/height/width (cm)',door);
for(const [j,user] of model.users.entries()){
  const {a,k,b,id}=play(send,user,door);
  console.log('Body',bodies[j],bits(a),'probe',probes[k],bits(b),'pose',poses[id],'score',reward(door,bodies[j],poses[id]));
  console.log('Relative measurements',measure(door,probes[0]),measure(door,probes[k]));
}
const traces=load(label+'-main');
const avg=v=>v.reduce((s,x)=>s+x,0)/v.length;
console.log('Original / interchanged / relabelled',avg(Object.entries(metrics).filter(([k])=>k.startsWith('net')).map(([,m])=>m.main.score)),
  avg(swap.map(x=>x.raw.score)),avg(swap.map(x=>x.aligned.score)));
console.log('Both symbols silent',traces.filter(t=>!t[2]&&!t[4]).length);
console.log('Continuously silent input replay, pass count',
  weigh(()=>0,model.users,evaluation).pass);
console.log('Same door, different second query',traces.filter(([i,j,a,k],q)=>!j&&k!==traces[q+1][3]).length);
console.table([0,1,2,3].map(a=>{
  const ids=traces.filter(t=>!t[1]&&t[2]===a).map(t=>t[0]);
  return {symbol:bits(a),doors:ids.length,right:ids.filter(i=>evaluation[i][0]>0).length,
    lowerThan170:ids.filter(i=>evaluation[i][1]<170).length,
    probeA:probes[model.users[0].ask[a]].join(','),probeB:probes[model.users[1].ask[a]].join(',')};
}));
console.log('First symbols for door at x=-20..20 step 1, width '+door[2]+' cm. A=00 B=01 C=10 D=11');
for(let h=185;h>=155;h-=2)console.log(h,Array.from({length:41},(_,i)=>
  'ABCD'[readAt(send,[i-20,h,door[2]],0)]).join(''));
