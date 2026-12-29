// Single-view, forward-facing dToF. Coordinates and distances in cm.
// Neither variant uses scene geometry, contacts, future poses or histograms.
import {RATE} from '../../model.mjs';
import {createFeedback} from '../sense.mjs';

const RAD=Math.PI/180, EPS=1e-8, BAND=6, RECENT=2/RATE, WINDOW=.85;

// Intersect each corner ray with the plane S = measured centre S. Pitch
// makes the footprint a trapezoid; its bounding box is a conservative proxy.
function footprints({cols,rows,fov,vfov,pitch}){
  const c=Math.cos(pitch*RAD),s=Math.sin(pitch*RAD);
  const hx=Math.tan(fov*RAD/2)*2/cols,hy=Math.tan(vfov*RAD/2)*2/rows;
  return Array.from({length:cols*rows},(_,i)=>{
    const u=(i%cols-cols/2)*hx,v=(rows/2-Math.floor(i/cols))*hy;
    const top=c-v*s,bottom=c-(v-hy)*s;
    return [Math.min(u/top,u/bottom),Math.max((u+hx)/top,(u+hx)/bottom),
      ((v-hy)*c+s)/bottom,(v*c+s)/top];
  });
}

function observe(frame,lens){
  const v=frame.views[0],grid=new Array(v.depth.length),hits=[];
  for(let i=0;i<v.depth.length;i++){
    if(!(v.depth[i]>0))continue;
    const p=frame.points[hits.length].slice(),d=p[2]-v.s,b=lens[i];
    const hit={i,p,s:p[2],x0:v.x+b[0]*d,x1:v.x+b[1]*d,
      y0:v.y+b[2]*d,y1:v.y+b[3]*d,ex:0,ey:0,estimate:null};
    grid[i]=hit;
    hits.push(hit);
  }
  // A missing neighbour makes a *candidate* extremity, not an observation
  // of free space. Ignore edges at the lens boundary (possible clipping).
  const {cols}=v;
  const boundary=(a,b)=>!b||Math.abs(a.s-b.s)>BAND;
  for(const h of hits){
    const i=h.i,col=i%cols;
    if(col>0&&boundary(h,grid[i-1]))h.ex|=1;
    if(col<cols-1&&boundary(h,grid[i+1]))h.ex|=2;
    if(i+cols<grid.length&&boundary(h,grid[i+cols]))h.ey|=1;
    if(i>=cols&&boundary(h,grid[i-cols]))h.ey|=2;
  }
  return hits;
}

function overlap(a,b){
  return Math.abs(a.s-b.s)<=BAND && Math.min(a.x1,b.x1)-Math.max(a.x0,b.x0)>EPS
    && Math.min(a.y1,b.y1)-Math.max(a.y0,b.y0)>EPS;
}

// A positive return from either of the two preceding exposure slots suffices.
// Never compare cells from the same exposure, even if several are contiguous.
function confirmed(hit,history,t){
  for(let i=history.length-1;i>=0&&history[i].t>=t-RECENT-EPS;i--){
    for(const old of history[i].hits)if(overlap(hit,old))return true;
  }
  return false;
}

// Each accepted point keeps a private feasible interval on each axis. Use
// raw observations for association, not previous estimates (no evidence loop).
function tighten(est,h,axis){
  if(!est)return;
  const lo=Math.max(est.lo[axis],axis?h.y0:h.x0);
  const hi=Math.min(est.hi[axis],axis?h.y1:h.x1);
  if(hi-lo<=EPS || (lo<=est.lo[axis]+EPS&&hi>=est.hi[axis]-EPS))return;
  est.lo[axis]=lo;
  est.hi[axis]=hi;
  est.point[axis]=(lo+hi)/2;
}

function refine(hit,history){
  const est=hit.estimate={lo:[hit.x0,hit.y0],hi:[hit.x1,hit.y1],point:hit.p.slice()};
  if(!hit.ex&&!hit.ey)return est.point;
  for(let i=history.length-1;i>=0;i--){
    let x=null,y=null,dx=Infinity,dy=Infinity;
    for(const old of history[i].hits){
      if(!overlap(hit,old))continue;
      const dist=(old.p[0]-hit.p[0])**2+(old.p[1]-hit.p[1])**2+(old.s-hit.s)**2;
      if((hit.ex&old.ex)&&dist<dx){x=old;dx=dist}
      if((hit.ey&old.ey)&&dist<dy){y=old;dy=dist}
    }
    // Update held copies too, from this tick on. No new age or extra votes.
    if(x){tighten(est,x,0);tighten(x.estimate,hit,0)}
    if(y){tighten(est,y,1);tighten(y.estimate,hit,1)}
  }
  return est.point;
}

export function temporal(cfg,mode){
  if(mode!=='confirm'&&mode!=='refine')throw Error('Unknown temporal mode: '+mode);
  const score=createFeedback(cfg,false),history=[];
  let last=-Infinity,lens=null;
  return (pose,frame)=>{
    let delivered=null;
    const update=[];
    if(frame&&frame.t>last+EPS&&frame.t<=pose.t+EPS){
      if(frame.views.length!==1)throw Error('temporal requires one calibrated camera');
      last=frame.t;
      lens??=footprints(frame.views[0]);
      const hits=observe(frame,lens),points=[];
      while(history.length&&history[0].t<last-WINDOW-EPS)history.shift();
      for(const hit of hits){
        if(!confirmed(hit,history,last))continue;
        const p=mode==='confirm'?hit.p:refine(hit,history);
        points.push(p);
        update.push(p.slice());
      }
      delivered={t:last,points};
      history.push({t:last,hits});
    }
    const out=score(pose,delivered);
    out.source=out.source?.slice()??null;
    out.update=update;
    return out;
  };
}
