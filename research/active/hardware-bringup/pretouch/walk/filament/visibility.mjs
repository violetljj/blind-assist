// Only the offline audit sees the matching negative, actual deadline and
// positions. Equal prefixes are a source of unavoidable ambiguity under
// the paired noise model. Unequal prefixes need not be separable in practice.
import {join} from 'node:path';
import {isDeepStrictEqual as equal} from 'node:util';
import {open,read} from '../sweep/pool.mjs';
import {load} from './report.mjs';
import {course} from './wires.mjs';

const EPS=1e-8;
const same=(a,b)=>a.length===b.length&&a.every((v,i)=>v===b[i]);
function diagnose(entry,pair){
  const [pos,neg]=entry.records,[r,q]=pair;
  const track=course(entry.scenes[0]);
  const deadline=track.stop-.80;
  if(Math.abs(track.stop-r.stop)>EPS||!r.positive||q.positive)throw Error('Wrong contact');
  let primary=true,dual=true,band=true,aux=true,signal=true,samples=0;
  const last=track.poses.findLast(p=>p.t<=deadline+EPS)?.t??-1;
  for(const [j,a] of pos.frames.entries()){
    const x=a.raw;
    if(x.t+.033>last+EPS)break;
    const b=neg.frames[j],y=b.raw;
    if(x.t!==y.t||!equal(a.measured,b.measured))throw Error('Unpaired inertial samples');
    primary&&=same(x.depth,y.depth);
    dual&&=same(x.secondary,y.secondary);
    signal&&=same(x.signal,y.signal);
    band&&=same(x.band,y.band);
    aux&&=same(x.weak.window,y.weak.window);
    samples++;
  }
  const ok=t=>t!==null&&t<=deadline+EPS;
  const a=r.views.main,b=q.views.main;
  const hit=channel=>ok(a.alarms[channel].related);
  const window='window.centre',star='star.centre';
  const point=ok(a.point),withBand=point||ok(a.extra.window),withStar=point||ok(a.extra.star);
  if(!samples||hit('D')&&!point||hit(window)&&!withBand||hit(star)&&!withStar)
    throw Error('Unsupported credit '+r.id);
  for(const [identical,channel] of [[primary,'D'],[primary&&band,window],[primary&&band,star]]){
    if(!identical)continue;
    const t=a.alarms[channel].first,v=b.alarms[channel].first;
    if(ok(t)!==ok(v)||ok(t)&&t!==v)throw Error('Different behaviour on same prefix');
  }
  const gained=hit(window)&&!hit('D'),ambiguous=primary&&aux;
  return {n:1,sameDepth:+primary,sameDepthSignal:+(primary&&signal),
    sameDual:+(primary&&dual),sameDepthBand:+(primary&&band),sameDepthCandidates:+ambiguous,
    point:+point,withBand:+withBand,withStar:+withStar,
    primary:+hit('D'),timely:+hit(window),gained:+gained,
    identicalHit:+(ambiguous&&hit(window)),shared:+(primary&&hit('D')),
    addedPreviouslyBlind:+(gained&&!point),lost:+(!hit(window)&&hit('D'))};
}

function bin(out,name,values){
  const v=out[name]??={};
  for(const [k,x] of Object.entries(values))v[k]=(v[k]??0)+x;
}

export function visibility(root,key){
  const dir=join(root,'records',key),{run}=open(dir,false);
  const {rows}=load(root,key,'port'),out={};
  let offset=0;
  for(let i=0;i<run.count;i++){
    for(const entry of read(dir,i)){
      const pair=rows[offset++],r=pair[0];
      if(entry.scenes[0].id!==r.id)throw Error('Pair order mismatch');
      if(!['rod','wire'].includes(r.group))continue;
      const stats=diagnose(entry,pair);
      for(const name of ['all','background/'+r.ambient,'band/'+Math.round(r.speed/10),
        'family/'+r.family,'thickness/'+r.h,'reflectance/'+r.rho,
        'pace/'+(r.speed<100?'slow':r.speed<135?'middle':'fast')])bin(out,name,stats);
    }
  }
  if(offset!==rows.length||!out.all)throw Error('Missing rod/wire observations');
  return out;
}
if(import.meta.main){
  const [root,key='main-all-far.arc.tile']=process.argv.slice(2);
  console.log(JSON.stringify(visibility(root,key)));
}
