// Local, single-thread benchmark of the warning policy (not optics, IMU,
// deserialisation, calibration, link or haptics). No claims about embedded CPUs.
import {join} from 'node:path';
import {cpus} from 'node:os';
import {open,read} from './pool.mjs';
import {replay} from './evaluate.mjs';
import {context} from './run.mjs';
import {wearable,primary} from './choices.mjs';
import {setting,pointLane,spatialLane,predictor} from './online.mjs';
import {fastPoint,level} from './ribbon.mjs';

function summary(values){
  values.sort((a,b)=>a-b);
  const n=values.length,total=values.reduce((a,b)=>a+b,0);
  const q=p=>values[Math.floor(p*(n-1))];
  return {n,total,mean:total/n,p50:q(.5),p95:q(.95),p99:q(.99)};
}

const clock=()=>performance.now()*1000;
function measure(name,observations,db,qb){
  const sample=[],idle=[],init=[];
  let active=0,early=0,first=0,firstEarly=0;
  for(const {calibration:cfg,ticks} of observations){
    let direct=false;
    const emit=(_,lane)=>{direct=lane==='point'};
    const start=clock();
    let step;
    switch(name){
      case 'p1':step=fastPoint(cfg);break;
      case 'R':step=predictor(cfg,null,{publish:emit});break;
      case 'liveD':step=predictor(cfg,db,{publish:emit});break;
      case 'armD':step=predictor(cfg,db,{publish:emit,shoulders:true});break;
      case 'regionalQ':step=predictor(cfg,qb,{publish:emit,regional:true});break;
      case 'pointOnly':{
        const fast=pointLane(cfg,setting(cfg,false));
        const empty={left:0,right:0,source:null,captured:null,part:null};
        step=(p,f)=>{
          const out=fast.begin(p,f);
          // Keep the watchdog fresh; no work by the auxiliary algorithm.
          fast.receive({t:p.t,answer:empty},p.t);
          fast.finish();
          return out??empty;
        };
        break;
      }
      case 'spatialOnly':{
        const slow=spatialLane(cfg,db,setting(cfg,false));
        step=(p,f)=>slow(p,f).answer;
        break;
      }
      default:throw Error('Unknown method');
    }
    init.push(clock()-start);
    let fired=false;
    for(const {p,f} of ticks){
      direct=false;
      const a=clock(),v=step(p,f),cost=clock()-a;
      (f?sample:idle).push(cost);
      if(level(v)>=.45){
        active++;early+=+direct;
        if(!fired){first++;firstEarly+=+direct;fired=true}
      }
    }
  }
  const fresh=summary(sample),repeat=summary(idle);
  return {name,init:summary(init),fresh,repeat,
    amortizedPerFrame:(fresh.total+repeat.total)/fresh.n,
    counts:{active,early,first,firstEarly}};
}

export function bench(root,reps=5){
  if(!Number.isInteger(reps)||reps<1||reps>15)throw Error('Invalid repetitions');
  const dir=join(root,'records','field'),{run}=open(dir);
  const items=[];
  for(let k=0;k<6;k++)items.push(...read(dir,Math.floor(run.count*(k+.5)/6)));
  const {branches}=context(root,wearable([primary]));
  const [,db,qb]=branches.map(b=>b.model);
  const trials=[false,true].map(quality=>items.map(({scene,record})=>{
    const {ticks,calibration}=replay(scene,record,primary,quality);
    return {ticks,calibration};
  }));
  const names=['p1','pointOnly','spatialOnly','R','liveD','armD','regionalQ'];
  const rounds=names.map(()=>[]),runOne=i=>measure(names[i],
    trials[+(names[i]==='regionalQ')],db,qb);
  for(let i=0;i<names.length;i++)runOne(i);
  for(let k=0;k<reps;k++)for(let j=0;j<names.length;j++){
    const i=(k+j)%names.length;
    rounds[i].push(runOne(i));
  }
  const median=rounds.map(samples=>{
    if(samples.some(x=>JSON.stringify(x.counts)!==JSON.stringify(samples[0].counts)))
      throw Error('Unstable trace');
    return samples.slice().sort((a,b)=>a.amortizedPerFrame-b.amortizedPerFrame)[reps>>1];
  });
  return {at:new Date(),node:process.version,cpu:cpus()[0].model,digest:run.digest,
    trials:items.length,units:'microseconds',reps,mode:primary,
    models:[db,qb].map(m=>({quality:m.quality,bytes:Buffer.byteLength(JSON.stringify(m))})),
    median,rounds};
}
if(import.meta.main)console.log(JSON.stringify(bench(process.argv[2],Number(process.argv[3]??5))));
