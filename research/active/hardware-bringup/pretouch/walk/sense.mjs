// Camera coordinates are in world centimetres, +S forward; depth is optical, not slant range.
import {body, RATE} from '../model.mjs';

const RAD=Math.PI/180, NEAR=25, FAR=400, EPS=1e-8;
const clamp=x=>Math.max(0,Math.min(1,x));

function optics(cfg) {
  const cols=cfg.res, rows=cols===8?8:cols*2/3;
  const vfov=2*Math.atan(Math.tan(cfg.fov*RAD/2)*rows/cols)/RAD;
  return {pitch:cfg.pitch,fov:cfg.fov,vfov,cols,rows};
}

export function rig(cfg,pose) {
  const lens=optics(cfg), top=cfg.height-pose.duck;
  const at=(dx,down,advance)=>({x:pose.x+dx,y:top-down,s:pose.s+advance,...lens});
  if(cfg.mount==='dual')return [at(-17,39,13),at(17,39,13)];
  if(cfg.mount==='head')return [at(pose.lean,13.5,12)];
  return [at(0,41,16)];
}

// Pixel centre rays, top row first. All three mounts have calibrated orientation.
function slopes(lens) {
  const {cols,rows,pitch,fov}=lens;
  const step=2*Math.tan(fov*RAD/2)/cols;
  const sn=Math.sin(pitch*RAD),cs=Math.cos(pitch*RAD);
  const dx=Float64Array.from({length:cols},(_,i)=>(i+.5-cols/2)*step);
  const dy=new Float64Array(rows),ds=new Float64Array(rows);
  for(let j=0;j<rows;j++){
    const up=(rows/2-.5-j)*step;
    dy[j]=up*cs+sn; ds[j]=cs-up*sn;
  }
  return {dx,dy,ds};
}

// First surface in front of the lens, including sub-NEAR occluders. Intersect
// the Y and S slabs just once per scanline before testing individual columns.
function raster(camera,{dx,dy,ds},boxes) {
  const {cols,rows,x,y,s}=camera;
  const distance=new Float64Array(cols*rows).fill(Infinity);
  for(const b of boxes){
    const x0=b.x0-x,x1=b.x1-x,y0=b.y0-y,y1=b.y1-y,s0=b.s0-s,s1=b.s1-s;
    for(let j=0;j<rows;j++){
      let lo=0,hi=FAR;
      if(Math.abs(ds[j])<1e-12){if(s0>0||s1<0)continue}
      else if(ds[j]>0){lo=Math.max(lo,s0/ds[j]);hi=Math.min(hi,s1/ds[j])}
      else {lo=Math.max(lo,s1/ds[j]);hi=Math.min(hi,s0/ds[j])}
      if(hi<lo)continue;
      if(Math.abs(dy[j])<1e-12){if(y0>0||y1<0)continue}
      else if(dy[j]>0){lo=Math.max(lo,y0/dy[j]);hi=Math.min(hi,y1/dy[j])}
      else {lo=Math.max(lo,y1/dy[j]);hi=Math.min(hi,y0/dy[j])}
      if(hi<lo)continue;
      // All supported horizontal resolutions are even: no zero X slopes.
      for(let i=0,k=j*cols;i<cols;i++,k++){
        if(distance[k]<=lo)continue;
        const entry=dx[i]>0?x0:x1, exit=dx[i]>0?x1:x0;
        const t=Math.max(lo,entry/dx[i]);
        if(t<=hi && t<=exit/dx[i] && t<distance[k])distance[k]=t;
      }
    }
  }
  return distance;
}

// Each pixel has its own stream: missing a return in one part of the image
// must not alter the noise of later pixels, especially when replaying a fork.
function randomUnit(index){
  let v=Math.imul(index^(index>>>16),0x7feb352d);
  v=Math.imul(v^(v>>>15),0x846ca68b);
  return ((v^(v>>>16))>>>0)/4294967296;
}

export function createSensor(cfg,objects) {
  const rays=slopes(optics(cfg));
  const boxes=objects.map(({x,y,s,w,h,d})=>({
    x0:x-w/2,x1:x+w/2,y0:y-h/2,y1:y+h/2,s0:s-d/2,s1:s+d/2
  }));
  return (pose,frameIndex)=>{
    const points=[];
    const views=rig(cfg,pose).map((camera,eye)=>{
      const raw=raster(camera,rays,boxes),depth=new Float32Array(raw.length);
      const seed=cfg.seed^Math.imul(frameIndex+1,0x9e3779b9)^Math.imul(eye+1,0x85ebca6b);
      for(let k=0;k<raw.length;k++){
        const t=raw[k];
        if(t<NEAR||t>FAR)continue; // No seeing through a nearer invalid surface.
        const key=seed^(k<<1);
        if(cfg.noise && randomUnit(key)<.20)continue;
        depth[k]=cfg.noise?Math.max(NEAR,Math.min(FAR,t+4*randomUnit(key^1)-2)):t;
        const i=k%camera.cols,j=(k/camera.cols)|0,z=depth[k];
        points.push([camera.x+rays.dx[i]*z,camera.y+rays.dy[j]*z,camera.s+rays.ds[j]*z]);
      }
      return {...camera,depth};
    });
    return {t:pose.t,views,points};
  };
}

const MAX_DRAW=384, MARGIN=6, HORIZON=1.6;
function displayPoints(history) {
  const count=history.reduce((n,f)=>n+f.points.length,0);
  if(count<=MAX_DRAW)return history.flatMap(f=>f.points);
  const out=[],stride=count/MAX_DRAW;
  let index=stride/2;
  for(const {points} of history){
    while(index<points.length){out.push(points[Math.floor(index)]);index+=stride}
    index-=points.length;
  }
  return out;
}

// Only delivered observations enter this closure. World points rely on known
// sensor calibration + pose; the renderer and reference contacts are not used.
export function createFeedback(cfg,draw=true) {
  const history=[],hold=cfg.hold/1000,delay=cfg.delay/1000;
  let points=[],last=-Infinity;
  return (pose,frame)=>{
    let changed=false;
    if(frame && frame.t>last && frame.t<=pose.t+EPS){
      last=frame.t;
      history.push({t:frame.t,points:frame.points});changed=true;
    }
    // Hold the latest delivered sample until the next exposure is due. New
    // empty frames age old points too; silence must not freeze the last alarm.
    const cutoff=Math.max(last,pose.t-delay-1/RATE)-hold;
    while(history.length && history[0].t<cutoff-EPS){history.shift();changed=true}
    if(draw&&changed)points=displayPoints(history);
    const top=cfg.height-pose.duck;
    const forms=body(top,pose.lean);
    const width=Math.max(26,Math.abs(pose.lean)+10)+MARGIN;
    const horizon=cfg.speed*HORIZON;
    let left=0,right=0,best=0,part=null,latest=-Infinity,source=null,captured=null;
    for(const f of history){
      if(f.points.length)latest=f.t;
      for(const p of f.points){
        const x=p[0]-pose.x,y=p[1],s=p[2]-pose.s;
        if(s < -13-MARGIN || s>horizon+13 || Math.abs(x)>width ||
           y>top+MARGIN || y<top-80-MARGIN)continue;
        for(const form of forms){
          const dx=x-form.p[0],dy=y-form.p[1],r=form.r;
          if(Math.abs(dx)>r[0]+MARGIN||Math.abs(dy)>r[1]+MARGIN)continue;
          // q is the minimum normalized radius reached along a forward sweep
          // with the current pose held. A point behind us is not projected ahead.
          const back=Math.min(0,s);
          const cross=(dx/r[0])**2+(dy/r[1])**2;
          const q2=cross+(back/r[2])**2;
          const margin=q2>1?Math.sqrt(dx*dx+dy*dy+back*back)*(1-1/Math.sqrt(q2)):0;
          if(margin>=MARGIN)continue;
          const advance=s-r[2]*Math.sqrt(Math.max(0,1-cross));
          const score=(1-margin/MARGIN)*clamp(1-advance/horizon);
          if(score<=0)continue;
          // Direction is the side under pressure, not the way to turn.
          const side=form.id==='head'||form.id==='neck'?dx:x;
          left=Math.max(left,score*(1-clamp(side/6)));
          right=Math.max(right,score*(1-clamp(-side/6)));
          if(score>best){best=score;part=form.id;source=p;captured=f.t}
        }
      }
    }
    const confidence=clamp(1-(pose.t-latest)/(delay+hold+1/RATE));
    return {left,right,confidence,part,points,source,captured};
  };
}
