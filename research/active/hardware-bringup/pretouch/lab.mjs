import {config,MODELS,RATE,endTime} from './model.mjs';
import {contacts} from './contact.mjs';
import {makeCamera} from './observe.mjs';
import {policy} from './predict.mjs';

export const TARGET=.80; // illustrative scoring cut, NOT a human reaction-time estimate
export const VERSION='pretouch-1.0';
const EPS=1e-8;
function score(frames,key,hit,duration) {
  // Replay is counterfactual beyond first contact. Never count alerts after it as prevention.
  const stop=hit?.time??duration;
  let first=null,requests=0,on=false,lost=false,part=null,lastOn=null;
  for(const {now,predictions} of frames){
    if(now>stop+EPS)break;
    const p=predictions[key];
    if(p.alarm && !on)requests++;
    if(p.alarm && first===null){first=now;part=p.part}
    if(p.alarm)lastOn=now;
    if(!p.alarm && on && hit && now<stop-EPS)lost=true;
    on=p.alarm;
  }
  const lead=(first===null||!hit)?null:Math.max(0,stop-first);
  const outcome=hit?(first===null?'miss':lead+EPS<TARGET?'late':'timely'):(first===null?'quiet':'false');
  return {first,lead,part,outcome,requests,lost,lastOn};
}

export function run(input={},keepFrames=true) {
  const c=config(input);
  const calibration={height:c.height,speed:c.speed,hold:c.hold};
  const sense=makeCamera(c),rules=MODELS.map(k=>policy(k,calibration));
  const duration=endTime(c),frames=[];
  for(let n=0;n/RATE+c.delay/1000<=duration+EPS;n++){
    const {time,cols,rows,points,pose}=sense(n,n/RATE);
    const now=time+c.delay/1000;
    const predictions={};
    for(let i=0;i<MODELS.length;i++){
      const k=MODELS[i];
      predictions[k]=rules[i](k==='C'?{time,points,pose}:{time,points},now);
    }
    frames.push({now,time,count:points.length,pose,predictions,...(keepFrames?{points,cols,rows}:{})});
  }
  const hits=contacts(c),hit=hits[0]??null;
  const results=Object.fromEntries(MODELS.map(k=>[k,score(frames,k,hit,duration)]));
  return {version:VERSION,config:c,duration,hits,hit,results,validFrames:frames.filter(f=>f.count).length,
    frameCount:frames.length,...(keepFrames?{frames}:{})};
}

export function latest(trial,time) {
  const i=Math.floor((time-trial.config.delay/1000+EPS)*RATE);
  return i<0?null:trial.frames[Math.min(i,trial.frames.length-1)];
}

export function* suite() {
  for(const sensor of ['fine','rough'])for(const speed of [90,140])
    for(const level of [137,163,171,185])for(const edge of [-30,4,8,12,14,16,18,22,28,34])
      for(const shift of [-8,0,8])for(const motion of ['fixed','late'])
        yield config({sensor,speed,level,edge,shift,motion});
}

export function summarize(rows) {
  const out={total:rows.length,contacts:rows.filter(r=>r.hit).length,absent:rows.filter(r=>!r.validFrames).length};
  for(const key of MODELS){
    const tally={timely:0,late:0,miss:0,false:0,quiet:0,lost:0};
    for(const row of rows){
      const stat=row.results[key];
      tally[stat.outcome]++;
      if(stat.lost)tally.lost++;
    }
    out[key]=tally;
  }
  return out;
}

export function aggregate(rows) {
  const result={};
  for(const motion of ['all','fixed','late'])for(const sensor of ['all','fine','rough']){
    const key=[motion,sensor].filter(s=>s!=='all').join('_')||'all';
    result[key]=summarize(rows.filter(r=>(motion==='all'||motion===r.config.motion)
      &&(sensor==='all'||sensor===r.config.sensor)));
  }
  return result;
}
