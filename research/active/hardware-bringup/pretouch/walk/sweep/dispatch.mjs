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
    if(ds < -half||ds-half>1.15*(p.rate??cfg.speed))return false;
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
    queue=[{t:p.t,p,options:state.options,answer},...queue.slice(0,8)];
    return {p,quick,queue,aux,speed:p.rate??cfg.speed};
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

// Supply a delayed *map* instead of a delayed alert. Only move the decision
// clock forward. Do not guess where the torso is going to be or read ahead.
function refresh(state,past){
  const {p,speed,aux}=state;
  if(!past)return quiet;
  const age=p.t-past.t;
  if(age<=1e-8)return past.answer;
  const dx=Math.abs(p.x-past.p.x),head=Math.abs(p.lean-past.p.lean);
  if(dx+head>4||Math.abs(p.duck-past.p.duck)>3)return quiet;
  const options=past.options.map(a=>({...a,ttl:a.ttl-(p.s-past.p.s)/speed}));
  return resolve(p,{options},aux);
}

export function recheck(state,{lag,branch}){
  const {p,quick,queue}=state;
  const prior=lag<0?null:queue[lag];
  const age=p.t-(prior?.t??0);
  // Unlike a permanent gate, a missing output for >=150 ms degrades
  // explicitly to the independent point lane, never to "clear".
  if(age>=.15-1e-8)return quick.fast;
  const late=age>2/60+1e-8;
  if(quick.full||late&&quick.old&&branch!=='map')return quick.fast;
  if(branch==='fifo')return prior?.answer??quiet;
  const answer=refresh(state,prior);
  if(answer.source||!late||branch!=='open')return answer;
  const c=quick.point;
  if(!c||c.ttc>.98||c.d>-.6)return quiet;
  // A remembered, compatible near miss is not the same as an unobserved
  // point. Only loosen the latter if the next computation will be late.
  if(prior?.options.some(a=>Math.abs(a.c.s-c.s)<=9&&
    Math.hypot(a.c.x-c.x,a.c.y-c.y)<=21))return quiet;
  return quick.fast;
}

export function clockRoutes(prefix){
  const config={};
  for(const lag of [0,1,4,8])for(const branch of ['fifo','map','auto','open']){
    if(lag<=1&&branch!=='auto')continue;
    config[prefix+'-'+branch+'-'+lag]={lag,branch};
  }
  config[prefix+'-auto-off']={lag:-1,branch:'auto'};
  return config;
}

// Give the unanchored body part a separately visible tolerance. Current
// surgical comparison: no software delay, same point fast path as C.
export function guarded(state,{cut,reserve,credit,wide=false},forehead){
  const {quick,p,queue,aux}=state;
  const outside=part=>(part==='head'||part==='neck')!==forehead;
  if(quick.full||wide&&quick.point&&outside(quick.fast.part))return quick.fast;
  const options=queue[0].options.map(a=>outside(a.c.part)?
    {...a,confidence:Math.min(1,a.confidence+reserve)}:a);
  return resolve(p,{options},{...aux,cut,credit});
}

export function variants(name){
  const config={};
  const credit=name.startsWith('q')?0:.14;
  for(const cut of [.52,.58,.63,.70,.77])for(const bonus of [0,.10,.20]){
    config[[name,cut,bonus].join('-')]={cut,credit,reserve:bonus};
    if(!bonus)config[[name,cut,'wide'].join('-')]={cut,credit,reserve:0,wide:true};
  }
  return config;
}
