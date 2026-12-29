// Independent local surface candidates, world coordinates in cm.
// One packet contains one calibrated chest camera. Its projected points already
// reflect the pose estimate (including yaw/roll); don't undo that rotation.
import {RATE,body} from '../../model.mjs';

const BAND=7, EPS=1e-8, HOLD=.20;
const clamp=x=>Math.max(0,Math.min(x,1));

// Track a return, not an object ID. Share visibility, never alarm timestamps.
// The closest compatible support in the most recent matching exposure wins.
function track(a,memory){
  for(let i=memory.length-1;i>=0;i--){
    let best=25,match=null;
    for(const b of memory[i].pts){
      const ds=Math.abs(a.s-b.s),dx=Math.abs(a.x-b.x),dy=Math.abs(a.y-b.y);
      if(ds>9){
        if(a.s>b.s&&ds<22&&dx<20&&dy<18)a.flank=true;
        continue;
      }
      const diff=ds+dx+dy;
      if(diff<best){best=diff;match=b}
    }
    if(match){
      a.far=Math.max(a.far,match.far);
      a.count=match.count+1;
      a.flank||=match.flank;
      break;
    }
  }
  a.original=a.far;
}

function layer(frame,memory,variant){
  if(frame.views.length!==1)throw Error('lanes requires a single camera');
  const v=frame.views[0],cols=v.cols,pts=[],grid=[],pair=[];
  const step=2*Math.tan(v.fov*Math.PI/360)/cols;
  function store(depth,offset){
    for(let k=0;k<depth.length;k++){
      if(!(depth[k]>0))continue;
      const [x,y,s]=frame.points[pts.length];
      const a={x,y,s,w:depth[k]*step,k,far:s-v.s,count:0,flank:false};
      track(a,memory);
      grid[k+offset]=a;
      pts.push(a);
    }
  }
  store(v.depth,0);
  if(v.secondary)store(v.secondary,64);
  if(pts.length!==frame.points.length)throw Error('Bad point order');
  for(const a of pts){
    const k=a.k,i=k%cols;
    const same=b=>b&&Math.abs(b.s-a.s)<=BAND;
    const at=j=>j<0||j>=64?null:!v.secondary||same(grid[j])?grid[j]:grid[j+64];
    const left=i>0&&at(k-1),top=at(k-cols);
    const right=i<cols-1&&at(k+1),down=at(k+cols);
    a.wide=!!(same(left)||same(right));
    a.tall=!!(same(top)||same(down));
    for(const b of [left,right,top,down])if(same(b))a.far=Math.max(a.far,b.original);
    if(variant==='none')continue;
    if(same(left)){
      // Conditional mode requires 3 consecutive cells in one depth band.
      const third=b=>same(b)&&Math.abs(b.s-left.s)<=BAND;
      if(variant==='all'||i>1&&third(at(k-2))||third(right))pair.push([a,left]);
    }
    if(variant==='all'&&same(top))pair.push([a,top]);
  }
  return {t:frame.t,pts,pair};
}

// Angular prior for marginal points. Seeing a patch from far away suggests
// even a partly filled zone may fire. Conversely do not discard a sparse
// near-only return merely because its pixel centre misses the body.
function contact(a,b,age,x,y,r){
  const ax=Math.abs(x),ay=Math.abs(y),radius=Math.min(r[0],r[1]);
  const q=Math.hypot(x/r[0],y/r[1]);
  const width=b?(a.w+b.w)/2:a.w;
  const strong=clamp(((b?Math.max(a.far,b.far):a.far)-130)/50);
  const area=a.wide&&a.tall;
  const weak=!b&&a.count<3&&a.far<160&&age<.1&&!a.flank&&!area;
  const sliver=!b&&a.wide&&!a.tall&&a.far<160&&!a.flank&&a.count>=5&&ay<r[1]*.5&&ax>r[0];
  const lateral=ax/r[0]>ay/r[1];
  const penalty=!b&&area&&lateral ? .25 : .15;
  const frac=sliver?-.15:(a.flank||b?.flank) ? .34 : penalty*strong-(weak ? .4 : 0)*(1-strong);
  const scale=Math.max(0,1+frac*width/Math.max(1,ax,ay));
  const adjusted=lateral?Math.hypot(x*scale/r[0],y/r[1]):Math.hypot(x/r[0],y*scale/r[1]);
  const overlap=(1-adjusted)*radius;
  // Preserve p1's immediate unpadded point if it penetrates deeply, or
  // a persistent run fits with a fraction of a cell spare on both axes.
  const fits=q<.94&&a.count>=1&&a.wide&&ax+.23*a.w<=r[0]&&ay+.23*a.w<=r[1];
  const fast=!b&&(fits||(1-q)*radius>=(area?2.5:2));
  const raw=q<=1;
  if(!raw&&overlap<0)return null;
  if(age>EPS&&overlap<1.5)return null;
  const half=r[2]*Math.sqrt(Math.max(0,1-(raw?q:adjusted)**2));
  if(!raw){
    if(lateral)x*=scale;else y*=scale;
  }
  return {x,y,half,overlap,accepted:fast||overlap>=0};
}

function project(cfg,variant,memory,pose){
  const top=cfg.height-pose.duck,forms=body(top,pose.lean),events=[];
  const newest=memory.at(-1)?.t??-Infinity;
  for(let i=memory.length-1;i>=0;i--){
    const f=memory[i],age=newest-f.t;
    if(age>HOLD+EPS)break;
    function emit(a,b){
      const crown=b&&variant!=='all';
      if(crown&&Math.min(a.y,b.y)<top-8)return;
      for(const {id,p,r} of forms){
        const cx=pose.x+p[0],cy=p[1];
        if(crown&&(id!=='head'||(a.x-cx)*(b.x-cx)>0))continue;
        let x=a.x-cx,y=a.y-cy,s=a.s;
        if(b){
          // Exact closest point on a segment in normalised body section.
          // Endpoints get the point test separately in every variant.
          const u=(b.x-a.x)/r[0],v=(b.y-a.y)/r[1];
          if(!(u||v))continue;
          const t=-(x*u/r[0]+y*v/r[1])/(u*u+v*v);
          if(t<=0||t>=1)continue;
          x+=(b.x-a.x)*t;y+=(b.y-a.y)*t;s+=(b.s-a.s)*t;
        }
        if(Math.abs(x)>r[0]+14||Math.abs(y)>r[1]+14)continue;
        const m=contact(a,b,age,x,y,r);
        if(!m)continue;
        const horizon=(pose.rate??cfg.speed)*(b?1.10:1.15);
        const weight=.6+.4*clamp(m.overlap/4)-age*.5;
        events.push({s,half:m.half,accepted:m.accepted,horizon,weight,id,
          source:[cx+m.x,cy+m.y,s],t:f.t});
      }
    }
    for(const a of f.pts)emit(a,null);
    for(const [a,b] of f.pair)emit(a,b);
  }
  return events;
}

export function lanes(cfg,variant='full'){
  if(!['full','all','none','one'].includes(variant))throw Error('Unknown lanes variant');
  const memory=[],delay=cfg.delay/1000,hold=cfg.hold/1000;
  let last=-Infinity,old=null,events=[];
  return (p,f)=>{
    let refresh=!old||p.x!==old.x||p.duck!==old.duck||p.lean!==old.lean;
    const fresh=f&&f.t>last&&f.t<=p.t+EPS;
    if(fresh)last=f.t;
    const cutoff=Math.max(last,p.t-delay-1/RATE)-hold;
    while(memory.length&&memory[0].t<cutoff-EPS){memory.shift();refresh=true}
    if(fresh&&f.t>=cutoff-EPS){
      memory.push(layer(f,memory,variant));refresh=true;
    }
    if(refresh){
      events=project(cfg,variant,memory,p);
      old={x:p.x,lean:p.lean,duck:p.duck};
    }
    const expiry=p.t-delay-1/RATE-HOLD-EPS;
    let front=Infinity,best=0,left=0,right=0,winner=null;
    // One-layer ablation reserves the nearest potential intersection before
    // edge rejection. Full evaluates every candidate, including behind it.
    if(variant==='one')for(const e of events)
      if(e.s-p.s>=-e.half&&e.t>=expiry)front=Math.min(front,e.s);
    for(const e of events){
      const d=e.s-p.s;
      if(e.t<expiry||!e.accepted||e.s>front+10||d < -e.half||d-e.half>e.horizon)continue;
      const level=clamp(.46+.54*(1-Math.max(0,d-e.half)/e.horizon)*e.weight);
      if(level>best){winner=e;best=level}
      if(e.source[0]<=p.x)left=Math.max(left,level);
      if(e.source[0]>=p.x)right=Math.max(right,level);
    }
    return {left,right,part:winner?.id??null,source:winner?.source.slice()??null,captured:winner?.t??null};
  };
}
