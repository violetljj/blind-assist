// Fixed-latency fault injection. Only the delivery of the spatial result
// is delayed; it is not allowed to see later frames or change the point lane.
import {body} from '../../model.mjs';
import {basis} from './optical.mjs';
import {tracker,resolve,gate} from './relay.mjs';
import {level} from './ribbon.mjs';

const quiet=Object.freeze({left:0,right:0,part:null,captured:null,source:null});

// Check a square at the measured axial depth. Convexity gives coverage of
// this cross-section only, not the whole uncertainty cone or a real body.
export function enclosed(p,frame,cfg,fast,scale=1){
  if(!fast.source||frame?.t!==fast.captured)return false;
  const v=frame.views[0],a=body(cfg.height-p.duck,p.lean).find(b=>b.id===fast.part);
  let o=v;
  if(v.centres){
    let index=0,found=-1;
    for(const list of [v.depth,v.secondary])if(list)
      for(let i=0;i<64;i++)if(list[i]&&frame.points[index++]===fast.source)found=i;
    if(found<0)throw Error('Point did not come from a grid cell');
    o=v.centres[found];
  }
  const [x,y,s]=fast.source,[r,u,f]=basis(o);
  const depth=(x-o.x)*f[0]+(y-o.y)*f[1]+(s-o.s)*f[2];
  const h=depth*Math.tan(v.fov*Math.PI/360)/v.cols*scale;
  const [rx,ry,rs]=a.r;
  for(const i of [-h,h])for(const j of [-h,h]){
    const dx=(x-p.x-a.p[0]+r[0]*i+u[0]*j)/rx;
    const dy=(y-a.p[1]+r[1]*i+u[1]*j)/ry;
    const q=dx*dx+dy*dy;
    if(q>1)return false;
    const ds=s-p.s+r[2]*i+u[2]*j,half=rs*Math.sqrt(1-q);
    if(ds < -half||ds-half>1.15*cfg.speed)return false;
  }
  return true;
}

function direct(quick,branch){
  switch(branch){
    case 'A':return false;
    case 'P':return quick.old;
    case 'H':return quick.partial;
    case 'C':case 'W':return quick.full;
    default:throw Error('Unknown gate '+branch);
  }
}

// 1 clock tick is 1/60 s. A negative lag simulates a failed assistant.
// The watchdog uses only elapsed time since a delivered auxiliary update.
export function decision(state,{lag,branch}){
  const {p,queue,quick}=state;
  if(direct(quick,branch))return quick.fast;
  const past=lag>=0?queue[lag]:null;
  if(branch==='W'&&p.t-(past?.t??0)>2/60+1e-8&&quick.point&&
     (quick.old||quick.point.ttc<=.98&&quick.point.d<=-.6))return quick.fast;
  return past?.answer??quiet;
}

export function pipeline(cfg,model,params){
  const step=tracker(cfg,model);
  const aux={...params,bypass:false};
  let latest=null,queue=[];
  return (p,f,send)=>{
    if(f&&f.t<=p.t+1e-8&&(!latest||f.t>latest.t))latest=f;
    let quick;
    const state=step(p,f,basic=>{
      const old=gate(basic,params);
      const full=old&&enclosed(p,latest,cfg,basic.fast);
      const partial=full||old&&enclosed(p,latest,cfg,basic.fast,.5);
      quick={...basic,old,full,partial};
      if(send)send(quick);
    });
    const answer=resolve(p,state,aux);
    queue=[{t:p.t,answer},...queue.slice(0,8)];
    return {p,quick,queue};
  };
}

export function scheduled(cfg,model,params,route,emit=null){
  if(!Number.isInteger(route.lag)||route.lag< -1||route.lag>8)throw Error('Invalid lag');
  const step=pipeline(cfg,model,params);
  return (p,f)=>{
    let sent=false;
    const state=step(p,f,q=>{
      if(emit&&direct(q,route.branch)){
        emit(q.fast,'point');sent=true;
      }
    });
    const answer=decision(state,route);
    if(!sent&&emit&&level(answer)>=.45)
      emit(answer,answer===state.quick.fast?'watchdog':'occupancy');
    return answer;
  };
}

export function routes(prefix){
  const config={};
  for(const lag of [0,1,4,8]){
    for(const branch of ['A','P','H','C','W']){
      if(branch==='W'&&lag<=2)continue;
      config[prefix+branch+lag]={lag,branch};
    }
  }
  for(const branch of ['P','W'])config[prefix+branch+'off']={lag:-1,branch};
  return config;
}
