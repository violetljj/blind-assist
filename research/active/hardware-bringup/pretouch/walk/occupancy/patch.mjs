// Local continuous cross-sections of the returning surface, world cm.
// Neither the support envelope nor the level is a calibrated probability.
import {body,RATE} from '../../model.mjs';

const EPS=1e-8, BAND=7, RECENT=5;
const clamp=x=>Math.max(0,Math.min(x,1));

function surface(frame,join,history){
  if(frame.views.length!==1)throw Error('patch requires one camera');
  const view=frame.views[0],{cols,depth}=view;
  const segments=[],grid=[],planes=[];
  let count=0;
  function link(p,q){
    if(q&&Math.abs(q[2]-p[2])<=BAND)
      segments.push([p,q[0]-p[0],q[1]-p[1],q[2]-p[2]]);
  }
  for(let i=0;i<depth.length;i++){
    if(!(depth[i]>0))continue;
    const p=frame.points[count++].slice(),s=p[2];
    grid[i]=p;
    segments.push([p,0,0,0]);
    if(join){
      if(i%cols)link(p,grid[i-1]);
      link(p,grid[i-cols]);
    }
    if(planes.some(a=>Math.abs(s-a.s)<BAND))continue;
    // Carry a visibility statistic, not old alarm points. A faint side face
    // near a broad front face should not be counted as a new faint object.
    let far=s-view.s;
    for(const h of history)for(const a of h.planes)
      if(Math.abs(a.s-s)<35)far=Math.max(far,a.far);
    planes.push({s,far});
  }
  return {t:frame.t,segments,s:view.s,planes};
}

// Minimise the ellipse-normalised miss distance along each finite segment.
// Keep one candidate per local S slice and exposure, NOT a filled bounding box.
function contacts(frame,cx,cy,r){
  const minima=[];
  for(const [p,dx,dy,ds] of frame.segments){
    const x=(p[0]-cx)/r[0],y=(p[1]-cy)/r[1],u=dx/r[0],v=dy/r[1];
    const a=(u||v)?clamp(-(x*u+y*v)/(u*u+v*v)):0;
    const q2=(x+a*u)**2+(y+a*v)**2;
    if(q2>9)continue;
    const s=p[2]+a*ds;
    let hit=minima.find(m=>Math.abs(m.s-s)<=BAND);
    if(!hit){hit={s,t:frame.t,q2:Infinity};minima.push(hit)}
    if(hit.q2>q2){
      hit.q2=q2;
      hit.x=p[0]+a*dx;hit.y=p[1]+a*dy;hit.s=s;hit.d=s-frame.s;
    }
  }
  for(const m of minima)m.far=frame.planes.find(a=>Math.abs(m.s-a.s)<BAND)?.far??m.d;
  return minima;
}

// Near-only returns: allow occupied support up to half a zone toward the
// body. Long-visible returns: retract the edge slightly, since even partial
// angular coverage can cause a bin to fire. This is a prior, not free space.
function support(track,cx,cy,step){
  const weak=clamp((180-track.far)/50);
  let best=null;
  for(const m of track.recent){
    const shift=(.5*weak-.2*(1-weak))*m.d*step;
    const dx=m.x-cx,dy=m.y-cy;
    const f=Math.min(1,shift/Math.max(1,Math.abs(dx),Math.abs(dy)));
    m.x-=dx*f;m.y-=dy*f;m.q2*=(1-f)**2;
    if(!best||m.q2<best.q2)best=m;
  }
  return best;
}

function project(frames,pose,cfg,step){
  const list=[];
  for(const {id,p,r} of body(cfg.height-pose.duck,pose.lean)){
    const cx=p[0]+pose.x,cy=p[1],tracks=[];
    for(let i=frames.length-1;i>=0;i--){
      for(const m of contacts(frames[i],cx,cy,r)){
        let track=tracks.find(k=>Math.abs(m.s-k.ref.s)<=8&&
          Math.abs(m.x-k.ref.x)<21&&Math.abs(m.y-k.ref.y)<21);
        if(!track){track={ref:m,recent:[],far:0};tracks.push(track)}
        track.far=Math.max(track.far,m.far);
        if(track.recent.length<RECENT&&track.recent.at(-1)?.t!==m.t)track.recent.push(m);
      }
    }
    for(const track of tracks){
      const m=support(track,cx,cy,step);
      const sd=(Math.sqrt(m.q2)-1)*Math.min(r[0],r[1]);
      const side=id==='head'||id==='neck'?m.x-cx:m.x-pose.x;
      const reach=r[2]*Math.sqrt(Math.max(0,1-m.q2));
      list.push({m,id,sd,side,reach});
    }
  }
  return list;
}

export function patch(cfg,variant='full'){
  if(!['full','points'].includes(variant))throw Error('Unknown patch variant: '+variant);
  const history=[],delay=cfg.delay/1000,hold=cfg.hold/1000;
  const step=2*Math.tan(cfg.fov*Math.PI/360)/cfg.res;
  let last=-Infinity,cache=[],old=null;
  return (pose,f)=>{
    let refresh=!old||pose.x!==old.x||pose.lean!==old.lean||pose.duck!==old.duck;
    const fresh=f&&f.t>last+EPS&&f.t<=pose.t+EPS;
    if(fresh)last=f.t;
    const cutoff=Math.max(last,pose.t-delay-1/RATE)-hold;
    while(history.length&&history[0].t<cutoff-EPS){history.shift();refresh=true}
    if(fresh&&f.t>=cutoff-EPS){
      history.push(surface(f,variant==='full',history));refresh=true;
    }
    if(refresh){
      cache=project(history,pose,cfg,step);
      old={x:pose.x,lean:pose.lean,duck:pose.duck};
    }
    let best=0,left=0,right=0,winner=null;
    for(const h of cache){
      const {m,sd,side,reach}=h,d=m.s-pose.s;
      if(d < -reach)continue;
      // At 0.45 require BOTH lateral overlap and predicted entry within
      // 1.10 s. Nearness alone cannot override a still-positive clearance.
      const score=clamp(Math.min(.45-sd/6,1-(d-reach)/(cfg.speed*2)));
      if(score>best){winner=h;best=score}
      left=Math.max(left,score*(1-clamp(side/6)));
      right=Math.max(right,score*(1-clamp(-side/6)));
    }
    const m=winner?.m;
    return {left,right,part:winner?.id??null,source:m?[m.x,m.y,m.s]:null,captured:m?.t??null};
  };
}
