// Static-world sparse occupancy field (cm). No map of free space is kept.
import {RATE,body} from '../../model.mjs';

const EPS=1e-8, RAD=Math.PI/180, STEP=2, BAND=6, DECAY=.85, PRIOR=.22;
const clamp=x=>Math.max(0,Math.min(1,x));

// Only the depth raster, calibrated pose and valid points are used, never
// reflectivity or raw histograms. Depth here is world S, not slant range.
function observe(frame){
  const [v]=frame.views;
  const step=2*Math.tan(v.fov*RAD/2)/v.cols;
  const cs=Math.cos(v.pitch*RAD),sn=Math.sin(v.pitch*RAD);
  const depth=new Float64Array(v.depth.length);
  for(let i=0,j=0;i<depth.length;i++)if(v.depth[i]>0)depth[i]=frame.points[j++][2];
  return {t:frame.t,v,step,cs,sn,depth,raw:frame.points};
}

const shift=(a,b)=>a===b?0:a?-.26:.26;
const closer=(a,s)=>a>0&&s-a>BAND&&s-a<80;

// Project the candidate into an actual exposure. No vote for blank areas
// unless a nearby hit supports the *same* plane. Even then it is soft.
function vote(cell,f,origin=-1){
  const {x,y,s}=cell;
  const {v,step,cs,sn,depth}=f;
  const dx=x-v.x,dy=y-v.y,d=s-v.s;
  const z=d*cs+dy*sn;
  if(z<=0)return 0;
  const u=dx/(step*z)+v.cols/2, w=(d*sn-dy*cs)/(step*z)+v.rows/2;
  if(u<0||w<0||u>=v.cols||w>=v.rows)return 0;
  const i=Math.floor(u),j=Math.floor(w), p=j*v.cols+i;
  if(origin>=0&&p!==origin)return 0;
  const a=u-i-.5,b=w-j-.5;
  const left=i>0&&Math.abs(depth[p-1]-s)<=BAND;
  const right=i+1<v.cols&&Math.abs(depth[p+1]-s)<=BAND;
  const above=j>0&&Math.abs(depth[p-v.cols]-s)<=BAND;
  const below=j+1<v.rows&&Math.abs(depth[p+v.cols]-s)<=BAND;
  if(Math.abs(depth[p]-s)>BAND){
    if(depth[p]>0&&depth[p]<s-BAND)return (s-depth[p]<40)?-.8:0;
    if(depth[p]>s+BAND)return depth[p]-s<40?-1:-.04;
    return left||right||above||below?-.64:0;
  }
  // At a silhouette favour the supported side of the measured zone.
  // Large local S jumps may be grazing returns on a side or underside.
  const ex=left&&right?0:a-shift(left,right);
  const ey=above&&below?0:b-shift(above,below);
  const grazing=(i>0&&closer(depth[p-1],s))||(i+1<v.cols&&closer(depth[p+1],s))||
    (j>0&&closer(depth[p-v.cols],s))||(j+1<v.rows&&closer(depth[p+v.cols],s));
  return (grazing ? .25 : 1)*Math.max(.05,1-2.35*(ex*ex+ey*ey));
}

function evidence(c,f){
  const a=vote(c,f);
  if(a===0)return;
  c.mass+=a<0?-a:1;
  if(a>0){c.yes+=a;c.t=f.t}
}

function update(f,map,history,flat){
  const {v,step}=f;
  for(const cell of map.values()){
    cell.mass*=DECAY;
    cell.yes*=DECAY;
  }
  // Allocate only supported voxels near the upper-body corridor. The S
  // index is coarse but each voxel retains a continuous measured depth.
  for(let k=0;k<f.depth.length;k++){
    const s=f.depth[k];
    if(!s)continue;
    const d=v.depth[k];
    const w=d*step;
    const cx=v.x+(k%v.cols+.5-v.cols/2)*w;
    const cy=v.y+(v.rows/2-.5-Math.floor(k/v.cols))*w*f.cs+d*f.sn;
    const x0=Math.ceil(Math.max(v.x-38,cx-w*.55)/STEP-.5),x1=Math.floor(Math.min(v.x+38,cx+w*.55)/STEP-.5);
    const y0=Math.ceil(Math.max(v.y-50,cy-w*.55)/STEP), y1=Math.floor(Math.min(v.y+65,cy+w*.55)/STEP);
    for(let i=x0;i<=x1;i++)for(let j=y0;j<=y1;j++){
      const key=(i*512+j)*2048+Math.round(s/BAND);
      const prev=map.get(key);
      if(prev&&(prev.birth!==f.t||prev.s<=s))continue;
      const c={x:(i+.5)*STEP,y:j*STEP,s,birth:f.t,t:-Infinity,yes:0,mass:0,q:0};
      if(vote(c,f,k)<=0)continue;
      if(!flat)for(const old of history){
        c.yes*=DECAY;c.mass*=DECAY;
        evidence(c,old);
      }
      map.set(key,c);
    }
  }
  for(const c of map.values()){
    if(flat){
      // No multi-frame votes: retain only the stronger of this hit and
      // the decaying single-exposure peak.
      const q=vote(c,f);
      if(q>0&&q/(1+PRIOR)>=c.yes/(c.mass+PRIOR)){
        c.yes=q;c.mass=1;c.t=f.t;
      }
    }else evidence(c,f);
    c.q=c.yes/(c.mass+PRIOR);
  }
}

export function volume(cfg,variant='full'){
  const flat=variant==='flat';
  if(!flat&&variant!=='full')throw Error('Invalid volume model');
  const history=[],map=new Map();
  let near=[];
  let last=-Infinity;
  return (pose,frame)=>{
    const fresh=frame&&frame.t>last&&frame.t<=pose.t+EPS;
    if(fresh)last=frame.t;
    const cutoff=Math.max(last,pose.t-cfg.delay/1000-1/RATE)-cfg.hold/1000;
    while(history.length&&history[0].t<cutoff-EPS)history.shift();
    for(const [k,c] of map)if(c.t<cutoff-EPS)map.delete(k);
    if(fresh&&frame.t>=cutoff-EPS){
      const f=observe(frame);
      update(f,map,history,flat);
      // One-frame fallback for sparse echoes. Don't require a second
      // sighting before warning for a small isolated target.
      near=[];
      for(const [x,y,s] of frame.points){
        if(Math.abs(x-f.v.x)>34)continue;
        let prior=0;
        for(const old of history){
          if(old.t<frame.t-.45)continue;
          if(old.raw.some(p=>Math.abs(p[2]-s)<40&&Math.abs(p[0]-x)<30&&Math.abs(p[1]-y)<30))prior++;
          if(prior>=3)break;
        }
        near.push({x,y,s,t:frame.t,q:.57,sparse:prior<3});
      }
      history.push(f);
    }
    // Exact longitudinal entry into each ellipsoid, current pose held.
    const forms=body(cfg.height-pose.duck,pose.lean);
    let best=0,left=0,right=0,source=null,part=null,captured=null;
    for(const pool of [map.values(),near])for(const c of pool){
      const immediate=pool===near;
      if(immediate&&pose.t-c.t>cfg.delay/1000+1/RATE+EPS)continue;
      const s=c.s-pose.s;
      if(s<0||s>cfg.speed*1.4+13||c.q<.25)continue;
      for(const b of forms){
        const dx=c.x-pose.x-b.p[0],dy=c.y-b.p[1];
        const m=immediate?(c.sparse?3:1):0;
        if(Math.abs(dx)>b.r[0]+m||Math.abs(dy)>b.r[1]+m)continue;
        const a=1-(dx/(b.r[0]+m))**2-(dy/(b.r[1]+m))**2;
        if(a<0)continue;
        const ttc=(s-b.r[2]*Math.sqrt(a))/cfg.speed;
        const score=immediate
          ? c.q*clamp(((c.sparse?1.1:.48)-ttc)/.2)
          : c.q*clamp(a*4+.53)*clamp((1.35-ttc)/.4);
        if(score<=0)continue;
        const side=b.id==='head'||b.id==='neck'?dx:c.x-pose.x;
        left=Math.max(left,score*(1-clamp(side/6)));
        right=Math.max(right,score*(1-clamp(-side/6)));
        if(score>best){best=score;source=[c.x,c.y,c.s];captured=c.t;part=b.id}
      }
    }
    return {left,right,source,captured,part};
  };
}
