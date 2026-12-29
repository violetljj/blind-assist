// Portable, synchronous simulation API. No filesystem, DOM, renderer or network.
import {courses,generate,step} from './course.mjs';
import {VERSION,defaults,sizes,validateRun,reference,origin,logPath} from './run.mjs';
import {createPipeline,THRESHOLD} from './bench.mjs';
export {defaults,courses,THRESHOLD,VERSION};
export const LEAD=0.8;
const eps=1e-8;
const fields=['scene','sceneSeed','motion','cfg','rho','edit','until'];
const record=v=>!!v&&typeof v==='object'&&!Array.isArray(v);
function check(ok,msg){if(!ok)throw Error(msg)}
function checkKeys(obj,keys,what){
  check(record(obj),what+' must be an object');
  for(const k of Object.keys(obj))check(keys.includes(k),'Unknown '+what+' field: '+k);
}

function route(cfg,motion){
  if(!Array.isArray(motion)){
    check(['demo','return','straight'].includes(motion),'Use straight, demo, return or target waypoints');
    return reference(cfg,motion==='return'?'return':motion==='demo');
  }
  // Each waypoint sets new targets at the given forward position. Slew limits
  // apply throughout. A missing field preserves the previous target.
  let prev=-1;
  for(const w of motion){
    checkKeys(w,['s','x','lean','duck'],'waypoint');
    check(Number.isFinite(w.s)&&w.s>=0&&w.s<=cfg.length&&w.s>prev,'Waypoints must increase in s');
    for(const k of ['x','lean','duck'])if(Object.hasOwn(w,k)){
      const lim={x:80,lean:13,duck:40}[k];
      check(Number.isFinite(w[k])&&w[k]<=(lim)&&w[k]>=(k==='duck'?0:-lim),'Bad waypoint '+k);
    }
    prev=w.s;
  }
  const poses=[origin()],target={x:0,lean:0,duck:0};let i=0;
  while(poses.at(-1).s<cfg.length){
    const p=poses.at(-1);
    while(i<motion.length&&p.s+eps>=motion[i].s)Object.assign(target,motion[i++]);
    poses.push(step(p,target,cfg));
  }
  return poses;
}

export function prepare(spec={},poses=true){
  check(record(spec),'Expected a run object');
  if(spec.version!==undefined)return validateRun(spec);
  checkKeys(spec,fields,'run');
  const {scene=0,sceneSeed=17,motion='straight',cfg:patch={},rho,edit={},until='end'}=spec;
  checkKeys(patch,Object.keys(defaults),'cfg');
  check(Number.isInteger(sceneSeed)&&sceneSeed>=0&&sceneSeed<=2147483647,'Invalid sceneSeed');
  check(['end','contact'].includes(until),'Invalid until');
  check(Array.isArray(scene)||scene==='random'||(Number.isInteger(scene)&&courses[scene]),'Invalid scene');
  const boxes=Array.isArray(scene)?scene:scene==='random'?generate(sceneSeed):courses[scene].objects;
  checkKeys(edit,boxes.map(o=>o.id),'edit');
  if(rho!==undefined)check(Number.isFinite(rho)&&rho>=.01&&rho<=.95,'Invalid rho');
  const objects=boxes.map(o=>{
    const delta=Object.hasOwn(edit,o.id)?edit[o.id]:{};
    checkKeys(delta,Object.keys(sizes),'object');
    checkKeys(o,['id','name',...Object.keys(sizes)],'geometry');
    return {...o,...(rho===undefined?{}:{rho}),...delta};
  });
  const run=validateRun({version:VERSION,cfg:{...defaults,...patch},objects,poses:[origin()]});
  if(poses)run.poses=route(run.cfg,motion);
  return run;
}

// Scoring only. A measured support point must lie within 6 cm of exactly
// one obstacle. No true object id crosses the boundary into an online policy.
function assign(point,objects){
  if(!point)return null;
  let id=null;
  for(const o of objects){
    const x=Math.max(0,Math.abs(point[0]-o.x)-o.w/2);
    const y=Math.max(0,Math.abs(point[1]-o.y)-o.h/2);
    const d=Math.max(0,Math.abs(point[2]-o.s)-o.d/2);
    if(x*x+y*y+d*d>36)continue;
    if(id!==null)return null;
    id=o.id;
  }
  return id;
}

// policies: map of name -> (pose, deliveredFrameOrNull, defaultFeedback) =>
// {left,right,source?:[x,y,s],part?}. Arguments are read-only. All algorithms
// share one sensor pass; none receive scene geometry or future poses.
export function simulate(spec={},options={}){
  const {control,onStep,policies={},until=spec.until??'end',threshold=THRESHOLD}=options;
  check(until==='end'||until==='contact','Bad stop rule');
  check(Number.isFinite(threshold)&&threshold>0&&threshold<=1,'Bad threshold');
  check(!control||spec.version===undefined,'Control requires a new run');
  check(!Object.hasOwn(policies,'baseline'),'baseline is reserved');
  const run=prepare(spec,!control);
  const {cfg,objects,poses}=run;
  const receive=createPipeline(cfg,objects,false),log=logPath(cfg,objects);
  const active=[['baseline',null],...Object.entries(policies)].map(([name,algorithm])=>({
    name,algorithm,first:null,requests:0,seconds:0,on:false,byObject:new Map(),unassigned:0
  }));
  let frames=0,valid=0,zones=0,returns=0,steps=0,previous=0,hit=null,stop=0;
  for(let i=0;i<poses.length;i++){
    const p=poses[i],fresh=log.add(p);
    hit??=fresh[0]??null;
    stop=hit?.t??p.t;
    const dt=stop-previous;previous=stop;
    for(const a of active)if(a.on)a.seconds+=dt;
    const score=p.t<=stop+eps;
    if(!score&&until==='contact')break;
    const {frame,feedback}=receive(p);
    steps++;
    if(score&&frame){
      frames++;
      if(frame.points.length)valid++;
      returns+=frame.points.length;
      for(const view of frame.views)zones+=view.depth.length;
    }
    const outputs=onStep?Object.create(null):null;
    for(const a of active){
      const v=a.algorithm?a.algorithm(p,frame,feedback):feedback;
      const level=Math.max(v.left,v.right);
      check(Number.isFinite(level)&&level>=0&&level<=1,'Invalid prediction: '+a.name);
      const on=level>=threshold;
      const id=on&&score?assign(v.source,objects):null;
      if(score){
        if(on&&!a.on){a.first??=p.t;a.requests++}
        if(on){
          if(id===null)a.unassigned++;
          else if(!a.byObject.has(id))a.byObject.set(id,p.t);
        }
        a.on=on;
      }
      if(outputs)outputs[a.name]={...v,assigned:id};
    }
    onStep?.({index:i,pose:p,frame,outputs,fresh,score});
    if(hit&&until==='contact')break;
    if(control&&p.s<cfg.length){
      const target=control(p,frame,feedback)??{};
      checkKeys(target,['x','lean','duck'],'control');
      check(Object.values(target).every(Number.isFinite),'Nonfinite target');
      poses.push(step(p,target,cfg));
    }
  }
  const stats=Object.fromEntries(active.map(a=>{
    const {first,requests,seconds,unassigned}=a;
    const related=hit?a.byObject.get(hit.id)??null:null;
    const lead=related===null?null:Math.max(0,stop-related);
    const outcome=hit?(lead===null?(first===null?'silent':'unmatched'):lead+eps<LEAD?'late':'timely'):
      (first===null?'quiet':'alert');
    return [a.name,{outcome,first,related,lead,requests,seconds,unassigned}];
  }));
  return {run,events:log.events,result:{stop,hit,steps,frames,valid,zones,returns,...stats.baseline},
    policies:stats};
}
