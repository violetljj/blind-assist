// Batch adapter: same physical model and online policy as the walking engine.
// Sensor timestamps/exposure poses and geometric contacts are common to
// all trials with the same trajectory. Nothing from the judge enters feedback.
import {createToF} from '../tof.mjs';
import {createFeedback} from '../sense.mjs';
import {THRESHOLD,LEAD} from '../engine.mjs';
import {trial,station,layouts,pitches,albedos} from './cases.mjs';

const cache=new Map();
function path(i){
  if(cache.has(i))return cache.get(i);
  const {run,hit,stop}=trial(i);
  const {cfg,objects,poses}=run;
  const span=cfg.exposure/1000,history=[],inputs=[];
  let capture=0;
  const steps=[];
  for(const [j,p] of poses.entries()){
    if(p.t>stop+1e-8)break;
    history.push(p);
    while(history.length>1&&history[1].t<=p.t-span)history.shift();
    if(j%4===0){
      const samples=j===0?[p]:[5,3,1].map(k=>{
        const t=p.t-span*k/6;
        const m=history.findIndex(a=>a.t>=t);
        const a=history[m-1],b=history[m],u=(t-a.t)/(b.t-a.t);
        const at=name=>a[name]+u*(b[name]-a[name]);
        return {t,s:at('s'),x:at('x'),lean:at('lean'),duck:at('duck')};
      });
      inputs.push([p,j/4,samples]);
    }
    // Generate only frames delivered by the scoring deadline, not pending ones.
    const ready=inputs[capture]?.[0].t+cfg.delay/1000<=p.t+1e-8;
    steps.push({p,input:ready?inputs[capture++]:null});
  }
  const result={steps,hit,stop,cfg,object:objects[0]};
  cache.set(i,result);
  return result;
}

export function evaluate(i,mount,pitch,rho,ambient,seed){
  const {steps,hit,stop,cfg,object:o}=path(i);
  const c={...cfg,mount,pitch,ambient,seed};
  const sense=createToF(c,[{...o,rho}],station);
  const feedback=createFeedback(c,false);
  let requests=0,first=null,related=null,seconds=0,valid=0,frames=0;
  let on=false,previous=0,longest=0,start=null,lost=false,best=0;
  for(const {p,input} of steps){
    if(on)seconds+=p.t-previous;
    previous=p.t;
    const f=input?sense(...input):null;
    if(f){frames++;if(f.points.length)valid++}
    const v=feedback(p,f);
    const level=Math.max(v.left,v.right);
    best=Math.max(best,level);
    const active=level>=THRESHOLD;
    if(active&&!on){requests++;first??=p.t;start=p.t}
    if(!active&&on){
      longest=Math.max(longest,p.t-start);
      if(related!==null&&p.t<stop-1e-8)lost=true;
    }
    on=active;
    if(!active||!hit||related!==null)continue;
    // Same 6 cm unique association as engine.mjs, specialized to one solid.
    const [x,y,s]=v.source;
    const dx=Math.max(0,Math.abs(x-o.x)-o.w/2),dy=Math.max(0,Math.abs(y-o.y)-o.h/2);
    const ds=Math.max(0,Math.abs(s-o.s)-o.d/2);
    if(dx*dx+dy*dy+ds*ds<=36)related=p.t;
  }
  if(on){seconds+=stop-previous;longest=Math.max(longest,stop-start)}
  const lead=related===null?null:Math.max(0,stop-related);
  const outcome=hit?(lead===null?(first===null?'silent':'unmatched'):lead+1e-8<LEAD?'late':'timely'):
    (first===null?'quiet':'alert');
  return {i,mount,pitch,rho,ambient,seed,stop,hit:hit?.part??null,first,related,lead,outcome,
    requests,seconds,frames,valid,lost,longest,best};
}
export function solve({i,ambient,seed}){
  const rows=[];
  for(const pitch of pitches)for(const rho of albedos)for(const mount of layouts)
    rows.push(evaluate(i,mount,pitch,rho,ambient,seed));
  return rows.map(row=>JSON.stringify(row)+'\n').join('');
}
