// Trace the actual contributing measurement, not necessarily the latest or
// strongest return. Attribution is post hoc and never fed back to the policy.
import {pathToFileURL} from 'node:url';
import {isDeepStrictEqual} from 'node:util';
import {simulate,THRESHOLD} from './engine.mjs';
import {recall} from './pool.mjs';

export function diagnose(spec,{hist=false}={}){
  const recent=new Map(),alerts=[],firstByID=new Map();
  let previous=false,strongest=null;
  function explain(p,v){
    const record=recent.get(v.captured);
    if(!record||!v.source)return null;
    const {frame,delivered}=record;
    let offset=frame.points.indexOf(v.source);
    if(offset<0)throw Error('Untraceable point');
    for(const [eye,view] of frame.views.entries()){
      for(let k=0;k<view.depth.length;k++){
        if(!view.depth[k]||offset--!==0)continue;
        const z=view.zones?.[k];
        return {t:p.t,captured:v.captured,delivered,held:p.t-delivered,eye,zone:k,
          row:Math.floor(k/view.cols),col:k%view.cols,source:v.source,axial:view.depth[k],
          ...(z?{range:z.range,snr:z.snr,peak:z.peak,binNs:z.binNs,
            ...(hist?{hist:Array.from(z.hist)}:{})}:{}),
          left:v.left,right:v.right,part:v.part,assigned:v.assigned};
      }
    }
    throw Error('Invalid sparse-to-dense mapping');
  }
  const {result}=simulate(spec,{onStep({pose:p,frame,outputs:{baseline:v},score}){
    if(!score)return;
    if(frame){
      recent.set(frame.t,{frame,delivered:p.t});
      // max hold 1.8 s, transport 0.5 s, plus one capture period and one tick
      for(const time of recent.keys())if(time<p.t-2.5)recent.delete(time);
    }
    const level=Math.max(v.left,v.right),on=level>=THRESHOLD;
    if(on&&!previous)alerts.push(explain(p,v));
    if(on&&v.assigned&&!firstByID.has(v.assigned))firstByID.set(v.assigned,explain(p,v));
    if(level>0&&(!strongest||level>Math.max(strongest.left,strongest.right)))strongest=explain(p,v);
    previous=on;
  }});
  return {result,related:firstByID.get(result.hit?.id)??null,alerts,strongest};
}
if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href){
  const [dir,number,flag]=process.argv.slice(2);
  try{
    const {spec,row}=recall(dir,Number(number));
    const report=diagnose(spec,{hist:flag==='--hist'});
    const {values,id,...expected}=row;
    if(!isDeepStrictEqual(expected,report.result))throw Error('Mismatch at #'+id);
    console.log(JSON.stringify({id,values,...report}));
  }catch(err){console.error(err.message);process.exitCode=1}
}
