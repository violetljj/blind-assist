// Optical trials with shared observations; independent continuous contact and
// offline attribution. All policies consume only delivered frames and pose.
import {prepare,THRESHOLD,LEAD} from '../engine.mjs';
import {logPath} from '../run.mjs';
import {createFeedback} from '../sense.mjs';
import {scenes} from './scenes.mjs';
import {createArray} from './array.mjs';
import {makeRig,division} from './rigs.mjs';
import {temporal} from './temporal.mjs';
import {strategies,exposures} from './design.mjs';

const EPS=1e-8;
const cache=new Map();
export function path(id){
  if(cache.has(id))return cache.get(id);
  const scene=scenes[id],run=prepare(scene.spec);
  const {cfg,objects}=run,poses=run.poses.filter(p=>p.s<=400+EPS);
  const ledger=logPath(cfg,objects);
  for(const p of poses)ledger.add(p);
  const hit=ledger.events[0]??null;
  if(!!hit!==scene.positive||(hit&&hit.id!=='target'))throw Error('Bad contact '+id);
  const stop=hit?.t??poses.at(-1).t;
  const history=[],pending=[],steps=[];
  const span=cfg.exposure/1000;
  for(const [i,p] of poses.entries()){
    if(p.t>stop+EPS)break;
    history.push(p);
    while(history.length>1&&history[1].t<=p.t-span)history.shift();
    if(i%4===0){
      const samples=i===0?[p]:[5,3,1].map(k=>{
        const t=p.t-span*k/6;
        const m=history.findIndex(a=>a.t>=t);
        const a=history[m-1],b=history[m],u=(t-a.t)/(b.t-a.t);
        const at=name=>a[name]+u*(b[name]-a[name]);
        return {t,s:at('s'),x:at('x'),lean:at('lean'),duck:at('duck')};
      });
      pending.push([p,i/4,samples]);
    }
    const ready=pending.length&&pending[0][0].t+cfg.delay/1000<=p.t+EPS;
    steps.push({p,input:ready?pending.shift():null});
  }
  const value={steps,hit,stop,cfg,objects,scene};
  cache.set(id,value);
  return value;
}
function linked(point,boxes){
  if(!point)return false;
  let found=null;
  for(const o of boxes){
    const x=Math.max(0,Math.abs(point[0]-o.x)-o.w/2);
    const y=Math.max(0,Math.abs(point[1]-o.y)-o.h/2);
    const s=Math.max(0,Math.abs(point[2]-o.s)-o.d/2);
    if(x*x+y*y+s*s>36)continue;
    if(found!==null)return false;
    found=o.id;
  }
  return found==='target';
}
function makePolicy(cfg,model){
  switch(model){
    case 'single':return createFeedback({...cfg,hold:0},false);
    case 'memory':return createFeedback(cfg,false);
    case 'confirm':case 'refine':return temporal(cfg,model);
    case 'division':return division(cfg);
    default: throw Error('Unknown strategy '+model);
  }
}

// Offline only: the edge that separates these two paths. The oracle tells
// us which surface and axis to inspect, never whether to issue a warning.
function edge(id,box){
  const a=scenes[id&~1].spec.scene[0],b=scenes[id|1].spec.scene[0];
  const axis=a.x===b.x?'y':'x',sign=Math.sign(b[axis]-a[axis]);
  return {axis:axis==='x'?0:1,sign,goal:sign*box[axis]-box[axis==='x'?'w':'h']/2,
    front:box.s-box.d/2};
}
function measure(row,e,points){
  let best=Infinity;
  row.edges++;
  for(const p of points)if(Math.abs(p[2]-e.front)<=10)
    best=Math.min(best,e.sign*p[e.axis]);
  if(!Number.isFinite(best))return;
  row.seen++;
  const error=Math.abs(best-e.goal);
  row.err+=error;
  if(error<=3)row.good++;
}
export function evaluate(unit,a,observe){
  const {steps,hit,stop,cfg,objects,scene}=path(unit.id);
  const settings={...cfg,mount:a.mount,res:a.res,split:a.split,pitch:a.pitch,
    ambient:unit.ambient,seed:unit.seed};
  const boxes=objects.map(o=>o.id==='target'?{...o,rho:unit.rho}:o);
  const sensor=createArray(settings,boxes,makeRig,a.mode,a.lattice);
  const e=edge(unit.id,boxes[0]);
  const policies=strategies(unit,a).map(model=>({
    receive:makePolicy(settings,model),
    row:{...unit,...a,fold:scene.split,family:scene.family,variant:scene.variant,
      positive:scene.positive,model,stop,hit:hit?.part??null,frames:0,valid:0,
      first:null,related:null,peak:0,earlyPeak:0,edges:0,seen:0,good:0,err:0}
  }));
  for(const {p,input} of steps){
    const f=input?sensor(...input):null;
    for(const {receive,row} of policies){
      const v=receive(p,f);
      if(f){
        row.frames++;
        if(f.points.length)row.valid++;
        const d=e.front-f.views[0].s;
        if(a.mount==='chest'&&d>=100-EPS&&d<=210+EPS)measure(row,e,v.update??f.points);
      }
      const level=Math.max(v.left,v.right);
      if(!(level>=0&&level<=1))throw Error('Invalid feedback');
      row.peak=Math.max(row.peak,level);
      if(level>=THRESHOLD)row.first??=p.t;
      if(hit&&level>0&&linked(v.source,boxes)){
        if(p.t<=stop-LEAD+EPS)row.earlyPeak=Math.max(row.earlyPeak,level);
        if(level>=THRESHOLD)row.related??=p.t;
      }
      if(observe)observe(row.model,p,f,v);
    }
  }
  return policies.map(({row})=>{
    row.lead=row.related===null?null:Math.max(0,stop-row.related);
    row.outcome=hit?(row.lead===null?(row.first===null?'silent':'unmatched'):row.lead+EPS<LEAD?'late':'timely'):
      row.first===null?'quiet':'alert';
    return row;
  });
}
export function solve(unit){
  const rows=[];
  for(const cfg of exposures(unit))rows.push(...evaluate(unit,cfg));
  return rows.map(r=>JSON.stringify(r)+'\n').join('');
}
