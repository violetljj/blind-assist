// Measured surfaces and local clearance features. No simulator imports, other
// than the body dimensions. World cm, +S forward, no history from future ticks.
import {body} from '../../model.mjs';
import {borderFields,borderPower,border,boundary} from './edge.mjs';

const BAND=8, EPS=1e-8;
export const fields=[
  'cell','n','cols','rows','fill','spanS','paired','pointClear','segmentClear','difference',
  'projectedX','projectedY','head','shoulder','normPoint','normSegment','touching','overlap',
  'nearSupport','front','behind','slope','coreHits','wide','surfaceGap','coverage',
  'seen','recent','nearRatio','coarse','maxClear','minClear','meanClear','lastClear','variation',
  'lowerBound','upperBound','drift','recentMean','span','strongest','priorInside'
];
export const extras=['return','peak','fraction','surfaceRatio','relativeReturn',
  'olderPeak','olderMean','olderFraction'];

function components(frame,quality){
  const v=frame.views[0],nodes=Array(64),list=[];
  const pitchWidth=2*Math.tan(v.fov*Math.PI/360)/8;
  if(quality&&!v.signal)throw Error('Signal model requires per-zone net counts');
  let i=0;
  function layer(depth,signal,offset){
    for(let k=0;k<64;k++)if(depth[k]>0){
      const [x,y,s]=frame.points[i++];
      const o=v.centres?.[k]??v;
      const range=Math.hypot(x-o.x,y-o.y,s-o.s);
      const power=quality?signal[k]*(range/100)**2:0;
      nodes[k+offset]={x,y,s,w:pitchWidth*depth[k],k,power};
    }
  }
  layer(v.depth,quality?v.signal:null,0);
  if(v.secondary)layer(v.secondary,quality?v.secondarySignal:null,64);
  if(i!==frame.points.length)throw Error('Grid and point count mismatch');
  for(const node of nodes){
    if(!node||node.visited)continue;
    const set=[node],index=list.length;
    node.visited=true;node.index=index;
    let left=8,right=-1,top=8,bottom=-1,start=Infinity,end=-Infinity,peak=0,sum=0;
    for(let j=0;j<set.length;j++){
      const a=set[j],u=a.k%8,b=a.k>>3;
      left=Math.min(left,u);right=Math.max(right,u);
      top=Math.min(top,b);bottom=Math.max(bottom,b);
      start=Math.min(start,a.s);end=Math.max(end,a.s);
      peak=Math.max(peak,a.power);sum+=a.power;
      for(const k of [u===0?-1:a.k-1,u===7?-1:a.k+1,a.k-8,a.k+8]){
        if(k<0||k>=64)continue;
        for(let m=k;m<nodes.length;m+=64){
          const q=nodes[m];
          if(!q||q.visited||Math.abs(q.s-a.s)>BAND||Math.abs(q.s-node.s)>BAND)continue;
          q.visited=true;q.index=index;set.push(q);
        }
      }
    }
    // Only actual horizontal/vertical pairs. Do not cover the hull or skip
    // a blank cell. Whether a pair is good evidence is a separate decision.
    const edges=[];
    const cols=right-left+1,rows=bottom-top+1;
    for(const a of set)for(const k of [a.k%8===7?-1:a.k+1,a.k+8]){
      if(k<0||k>=64)continue;
      for(let m=k;m<nodes.length;m+=64){
        const b=nodes[m];
        if(b&&b.index===index&&Math.abs(a.s-b.s)<=BAND)edges.push([a,b]);
      }
    }
    list.push({set,edges,cols,rows,span:end-start,peak,mean:sum/set.length});
  }
  return list;
}

// Swept body is an axis-aligned ellipse in the transverse plane. Find the
// closest interpolated support on a single adjacent pair in scaled coordinates.
function clearance(g,forms,pose){
  let pt=Infinity,d=Infinity,chosen=null,touching=0;
  for(const a of forms){
    const [rx,ry,rz]=a.r,cx=pose.x+a.p[0],cy=a.p[1],scale=Math.min(rx,ry);
    for(const b of g.set){
      const x=(b.x-cx)/rx,y=(b.y-cy)/ry;
      const r2=x*x+y*y,md=(Math.sqrt(r2)-1)*scale;
      if(md<pt)pt=md;
      if(md<=0)touching++;
      if(md<d){
        chosen={...b,xn:x,yn:y,reach:rz*Math.sqrt(Math.max(0,1-r2)),part:a.id};
        d=md;
      }
    }
    for(const [b,c] of g.edges){
      const x=(b.x-cx)/rx,y=(b.y-cy)/ry;
      const u=(c.x-b.x)/rx,v=(c.y-b.y)/ry;
      const f=-(x*u+y*v)/(u*u+v*v||1);
      if(f<=0||f>=1)continue;
      const xn=x+f*u,yn=y+f*v,r2=xn*xn+yn*yn,md=(Math.sqrt(r2)-1)*scale;
      if(md<d){
        const at=k=>b[k]+f*(c[k]-b[k]);
        chosen={x:at('x'),y:at('y'),s:at('s'),w:at('w'),power:at('power'),
          xn,yn,reach:rz*Math.sqrt(Math.max(0,1-r2)),part:a.id};
        d=md;
      }
    }
  }
  return {...chosen,d,pt,touching};
}

function historyFor(c,history){
  const found=[];
  for(let i=history.length-1;i>=0;i--){
    const f=history[i];
    let best=Infinity,hit=null;
    for(const p of f.list){
      const dz=Math.abs(c.s-p.s),xy=Math.hypot(c.x-p.x,c.y-p.y);
      if(dz>BAND||xy>Math.max(c.w,p.w)+4)continue;
      const metric=xy+dz;
      if(metric<best){best=metric;hit=p}
    }
    if(hit)found.push(hit);
  }
  return found;
}

function features(g,c,all,past,quality){
  const {set,cols,rows}=g;
  const near=Math.max(4,c.w*1.5);
  let front=0,behind=0,gap=99;
  for(const p of all)if(p!==c){
    const dist=Math.hypot(c.x-p.x,c.y-p.y);
    if(dist>50)continue;
    if(p.s<c.s-BAND)front++;
    else if(p.s>c.s+BAND)behind++;
    else gap=Math.min(gap,dist);
  }
  let neighbors=0,slopes=0,core=0;
  for(const p of set){
    const dist=Math.hypot(p.x-c.x,p.y-c.y);
    if(dist>near)continue;
    neighbors++;
    if(dist<c.w*.79)core++;
    slopes=Math.max(slopes,Math.abs(p.s-c.s)/(c.w+1));
  }
  const n=past.length;
  let mean=0,peak=c.d,low=c.d,d2=0,recent=0,inside=0,sum=0,maxPower=c.peak,fraction=0;
  let upper=c.d+c.w/2,lower=c.d-c.w/2,coarse=c.w,minPt=c.pt;
  for(const [i,p] of past.entries()){
    mean+=p.d;d2+=p.d*p.d;
    peak=Math.max(peak,p.d);low=Math.min(low,p.d);
    if(i<3)recent+=p.d;
    if(p.pt<=0)inside++;
    lower=Math.max(lower,p.d-p.w/2);upper=Math.min(upper,p.d+p.w/2);
    minPt=Math.min(minPt,p.pt);coarse=Math.max(coarse,p.w);
    maxPower=Math.max(maxPower,p.peak);sum+=p.power;
    fraction+=p.power/(p.peak||1);
  }
  mean=n?mean/n:c.d;
  const prev=past[0],old=past[n-1],m=prev?.d??c.d;
  const z=[
    c.w,set.length,cols,rows,set.length/(cols*rows),g.span,g.edges.length,c.pt,c.d,c.pt-c.d,
    Math.abs(c.xn),Math.abs(c.yn),+(c.part==='head'),+(c.part==='left'||c.part==='right'),
    c.pt/c.w,c.d/c.w,c.touching,c.touching/set.length,
    neighbors,front,behind,slopes,core,cols>rows?1:0,gap,c.touching/Math.max(1,neighbors),
    n,prev?c.t-prev.t:1,n?inside/n:0,coarse,peak,low,mean,m,n?Math.sqrt(Math.max(0,d2/n-mean**2)):0,
    lower,upper,old?c.d-old.d:0,n?recent/Math.min(3,n):c.d,old?c.t-old.t:0,minPt,inside
  ];
  if(quality)z.push(c.power,c.peak,c.power/(c.peak||1),c.power/(g.mean||1),
    c.power/(maxPower||1),maxPower,n?sum/n:0,n?fraction/n:0);
  return z;
}

// Keep detached summaries, not references to previous candidate arrays.
// No class labels, material, motion regime, scene identifiers or clock index.
export function schema(edge=false){
  return edge?{fields:fields.concat(borderFields),extras:extras.concat(borderPower)}:{fields,extras};
}

export function surfaces(cfg,quality=false,edge=false){
  const history=[];
  let last=-Infinity;
  return (p,f)=>{
    if(!f||f.t<=last+EPS||f.t>p.t+EPS)return [];
    last=f.t;
    while(history.length&&history[0].t<last-.68-EPS)history.shift();
    const parts=body(cfg.height-p.duck,p.lean);
    const groups=components(f,quality);
    const list=groups.map(g=>{
      const c={...clearance(g,parts,p),t:f.t,peak:g.peak};
      if(edge)c.bound=border(g,c,quality);
      return c;
    });
    const candidates=[];
    for(const [i,c] of list.entries()){
      const delta=c.s-p.s;
      if(c.d>15||delta< -13||delta>(p.rate??cfg.speed)*1.55+13)continue;
      const past=historyFor(c,history);
      const inputs=features(groups[i],c,list,past,quality);
      if(edge){
        const z=boundary(c,past,parts,p,quality);
        inputs.splice(fields.length,0,...z.slice(0,borderFields.length));
        if(quality)inputs.push(...z.slice(borderFields.length));
      }
      candidates.push({x:c.x,y:c.y,s:c.s,reach:c.reach,d:c.d,pt:c.pt,part:c.part,t:f.t,inputs});
    }
    history.push({t:last,list});
    return candidates;
  };
}
