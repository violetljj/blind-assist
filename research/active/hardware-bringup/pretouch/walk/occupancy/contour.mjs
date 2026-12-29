// Static contour tracker, world centimetres, S forward.
import {body,RATE} from '../../model.mjs';

const EPS=1e-8, BAND=7, HORIZON=.94, SHORT_RANGE=155;
const clamp=x=>Math.max(0,Math.min(1,x));

// Contours follow the actual four-connected mask. Neither its convex hull
// nor its bounding box is treated as a filled surface.
function components(f){
  const {cols,rows,depth,pitch,fov,vfov}=f.views[0],grid=new Array(depth.length);
  const step=Math.tan(fov*Math.PI/360)/cols;
  const up=Math.tan(vfov*Math.PI/360)/rows*Math.cos(pitch*Math.PI/180);
  let j=0;
  for(let i=0;i<depth.length;i++){
    const d=depth[i];
    if(!(d>0))continue;
    const [x,y,s]=f.points[j++];
    // Signed sides X, -X, Y, -Y. Each edge is a minimum in its own axis.
    grid[i]={i,s,lo:[x-d*step,-x-d*step,y-d*up,-y-d*up],
      hi:[x+d*step,-x+d*step,y+d*up,-y+d*up]};
  }
  const groups=[];
  for(const seed of grid){
    if(!seed)continue;
    const cells=[seed],lo=seed.lo.slice(),hi=seed.hi.slice();
    grid[seed.i]=null;
    let z=0;
    for(const c of cells){
      z+=c.s;
      for(let k=0;k<4;k++){
        lo[k]=Math.min(lo[k],c.lo[k]);
        hi[k]=Math.min(hi[k],c.hi[k]);
      }
      for(const delta of [-1,1,-cols,cols]){
        const i=c.i+delta,n=grid[i];
        if(!n||Math.abs(n.s-seed.s)>BAND||Math.abs(c.s-n.s)>BAND)continue;
        if(Math.abs(delta)===1&&Math.floor(i/cols)!==Math.floor(c.i/cols))continue;
        cells.push(n); grid[i]=null;
      }
    }
    groups.push({t:f.t,cells,lo,hi,s:z/cells.length,range:z/cells.length-f.views[0].s});
  }
  return groups;
}

// For each edge, the innermost side of the terminal pixel is a bound
// supported by an actual echo; the outer side is only a tentative bound.
// A partially clipped view or weak target can make the latter too tight.
function fit(g,prev,raw,front){
  const lo=g.lo.slice(),hi=g.hi.slice();
  const history=prev?prev.history.filter(p=>g.t-p.t<=.55):[];
  const reach=Math.max(g.range,prev?.reach??0);
  const weak=history.length<4||reach<SHORT_RANGE;
  // A stable far-reaching track can reveal an edge with only a sliver
  // of the terminal pixel. For weak returns use closer to its centre.
  const softness=weak ? .44 : .23;
  for(let k=0;k<4;k++)hi[k]-=softness*(hi[k]-lo[k]);
  if(!raw){
    for(const old of history){
      for(let k=0;k<4;k++){
        hi[k]=Math.min(hi[k],old.hi[k]-softness*(old.hi[k]-old.lo[k]));
        lo[k]=Math.max(lo[k],old.lo[k]);
      }
    }
  }
  history.push({t:g.t,lo:g.lo,hi:g.hi});
  const b=hi.map((v,k)=>v-.08*Math.max(0,v-lo[k]));
  for(const k of [0,2])if(b[k]>-b[k+1]){
    b[k]=(b[k]-b[k+1])/2;
    b[k+1]=-b[k];
  }
  if(weak){
    for(let k=0;k<4;k++)b[k]-=.06*(g.hi[k]-g.lo[k]);
  }
  // A one-zone-wide rim immediately behind a stable, nearer front may
  // be its receding side. Do not assume that the rim extends inward.
  if(!raw)for(const old of front){
    const dz=g.s-old.g.s;
    if(dz<=BAND||dz>48||old.history.length<3)continue;
    for(let k=0;k<4;k++){
      const span=g.hi[k]-g.lo[k];
      if(-g.lo[k^1]-g.lo[k]>1.4*span)continue;
      if(old.b[k]<b[k]||old.b[k]>-g.lo[k^1]+2)continue;
      const j=k^2;
      if(Math.min(-old.b[j^1],-g.lo[j^1])<Math.max(old.b[j],g.lo[j]))continue;
      b[k]=Math.min(old.b[k],-b[k^1]);
    }
  }
  const tiles=[];
  for(const {s,lo,hi} of g.cells){
    const x0=Math.max(lo[0],b[0]),x1=Math.min(hi[0],-b[1]);
    const y0=Math.max(lo[2],b[2]),y1=Math.min(hi[2],-b[3]);
    if(x0<=x1&&y0<=y1)tiles.push({x0,x1,y0,y1,s});
  }
  // Inconsistent projection must not silently delete the entire object.
  if(!tiles.length&&!raw)return fit(g,prev,true,[]);
  return {g,history,tiles,b,reach};
}

function cost(a,b){
  const z=Math.abs(a.s-b.s);
  if(z>BAND)return Infinity;
  const dx=Math.max(a.lo[0]+b.lo[1],b.lo[0]+a.lo[1]);
  const dy=Math.max(a.lo[2]+b.lo[3],b.lo[2]+a.lo[3]);
  if(dx>1||dy>1)return Infinity;
  return z+.1*(dx+dy);
}

function update(tracks,frame,raw){
  const next=[],front=tracks.slice();
  for(const g of components(frame).sort((a,b)=>b.cells.length-a.cells.length)){
    let best=Infinity,pick=-1;
    for(const [i,old] of tracks.entries()){
      const value=cost(g,old.g);
      if(value<best){best=value;pick=i}
    }
    const prev=pick<0?null:tracks.splice(pick,1)[0];
    next.push(fit(g,prev,raw,front));
  }
  return next.concat(tracks);
}

export function contour(cfg,variant='full'){
  if(!['raw','full'].includes(variant))throw Error('Unknown contour variant');
  let last=-Infinity,tracks=[];
  return (pose,frame)=>{
    const fresh=frame&&frame.t>last+EPS&&frame.t<=pose.t+EPS;
    if(fresh)last=frame.t;
    const minTime=Math.max(last,pose.t-cfg.delay/1000-1/RATE)-cfg.hold/1000;
    tracks=tracks.filter(a=>a.g.t>=minTime-EPS);
    if(fresh&&frame.t>=minTime-EPS)tracks=update(tracks,frame,variant==='raw');

    let left=0,right=0,peak=0,source=null,captured=null,part=null;
    const forms=body(cfg.height-pose.duck,pose.lean);
    for(const {g,tiles,reach} of tracks)for(const c of tiles){
      const z=c.s-pose.s;
      if(z<0||z>cfg.speed*(HORIZON+1)+13)continue;
      for(const form of forms){
        const [rx,ry,rz]=form.r;
        const cx=form.p[0]+pose.x,cy=form.p[1];
        const x=Math.max(c.x0,Math.min(c.x1,cx)),y=Math.max(c.y0,Math.min(c.y1,cy));
        const q=((x-cx)/rx)**2+((y-cy)/ry)**2;
        if(q>2)continue;
        const margin=q===0 ? -Math.min(rx,ry) : Math.hypot(x-cx,y-cy)*(1-1/Math.sqrt(q));
        const ttc=(z-rz*Math.sqrt(Math.max(0,1-q)))/cfg.speed;
        const allowance=ttc<.6&&reach<SHORT_RANGE ? 1 : .5;
        const level=clamp(.45+Math.min(.5*(HORIZON-ttc),.16*(allowance-margin)));
        if(level<=0)continue;
        const side=x-(form.id==='head'||form.id==='neck'?cx:pose.x);
        left=Math.max(left,level*(1-clamp(side/6)));
        right=Math.max(right,level*(1-clamp(-side/6)));
        if(level>peak){peak=level;part=form.id;captured=g.t;source=[x,y,c.s]}
      }
    }
    return {left,right,part,captured,source};
  };
}
