// Geometric *features* of a local patch. Never trigger on a bounding box
// or attribute a collision to an inferred edge. The supporting point/segment
// comes from its measured connected component. Units: cm.
export const borderFields=[
  'widthCells','heightCells','edgeClear','optimistic','pessimistic','closestX','closestY',
  'maxOuter','minInner','outerMean','innerMean','prevMean','prevSlope','oldWidth','oldHeight',
  'xReach','yReach','insideShare','differentPart','apparentPrecision','rangeX','rangeY'
];
export const borderPower=[
  'fillClear','fillSide','fillTop','fillMean','fillMin','fillMax','fillVar','fillLate',
  'relativePeak','powerVar','powerWeighted','partiallyLit','fillTrend'
];

// For a vertical edge, a pixel with 0.2 of its neighbour's intensity
// suggests a surface covering the far 20% of that pixel. This is only
// a cue: slant, albedo, occlusion and range can have the same effect.
export function border(g,c,quality){
  let left=Infinity,right=-Infinity,low=Infinity,high=-Infinity;
  let lowX=0,highX=0,lowY=0,highY=0;
  const near=b=>Math.abs(b.x-c.x)<2.2*c.w&&Math.abs(b.y-c.y)<2.2*c.w;
  let n=0;
  for(const b of g.set)if(near(b)){
    left=Math.min(left,b.x);right=Math.max(right,b.x);
    low=Math.min(low,b.y);high=Math.max(high,b.y);
    n++;
  }
  if(!n)throw Error('Supporting edge outside local window');
  const width=right-left,height=high-low;
  if(quality){
    const edgeWeight=(k,bound,span)=>{
      if(span<.70*c.w)return 0;
      let local=0;
      for(const p of g.set)
        if(near(p)&&Math.abs(p[k]-bound)<.48*c.w)local=Math.max(local,p.power);
      return Math.min(.44,Math.max(-.44,local/(g.peak||1)-.5));
    };
    lowX=edgeWeight('x',left,width);highX=edgeWeight('x',right,width);
    lowY=edgeWeight('y',low,height);highY=edgeWeight('y',high,height);
  }
  return {left,right,low,high,width,height,lowX,highX,lowY,highY};
}

function extent(a,x,y,rx,ry,quality){
  const {left,right,low,high,lowX,highX,lowY,highY}=a.bound;
  const w=a.w;
  const dx=Math.max(left-x,x-right),dy=Math.max(low-y,y-high);
  const length=(u,v)=>(Math.hypot(Math.max(0,u)/rx,Math.max(0,v)/ry)-1)*Math.min(rx,ry);
  const centre=length(dx,dy);
  const lower=length(dx-.5*w,dy-.5*w),upper=length(dx+.5*w,dy+.5*w);
  const qx=left-x>x-right?lowX:highX,qy=low-y>y-high?lowY:highY;
  const filled=quality?length(dx-w*qx,dy-w*qy):0;
  return {centre,lower,upper,dx,dy,qx,qy,filled};
}

export function boundary(c,past,parts,p,quality){
  const part=parts.find(a=>a.id===c.part);
  const cx=p.x+part.p[0],cy=part.p[1],[rx,ry]=part.r;
  const track=[c,...past],n=track.length;
  let b;
  let lo=-Infinity,hi=Infinity,loMean=0,hiMean=0,total=0,first=0,moved=0,uncertain=0;
  let xmin=Infinity,xmax=-Infinity,ymin=Infinity,ymax=-Infinity,inside=0;
  let mean=0,min=Infinity,max=-Infinity,sq=0,peak=0,p2=0,maxPower=0,frac=0,sum=0,old=0;
  for(const a of track){
    const f=extent(a,cx,cy,rx,ry,quality);
    if(a===c)b=f;
    lo=Math.max(lo,f.lower);hi=Math.min(hi,f.upper);
    loMean+=f.lower;hiMean+=f.upper;
    total+=f.centre;first=f.centre;
    xmin=Math.min(xmin,f.dx);xmax=Math.max(xmax,f.dx);
    ymin=Math.min(ymin,f.dy);ymax=Math.max(ymax,f.dy);
    if(f.centre<=0)inside++;
    if(a.part!==c.part)moved++;
    uncertain+=a.w;
    if(quality){
      mean+=f.filled;sq+=f.filled*f.filled;
      min=Math.min(min,f.filled);max=Math.max(max,f.filled);
      peak+=a.peak;p2+=a.peak*a.peak;maxPower=Math.max(maxPower,a.peak);
      sum+=f.filled*a.peak;frac+=+(Math.min(f.qx,f.qy)<-.2);
      old=f.filled;
    }
  }
  const far=track.at(-1).bound;
  const z=[c.bound.width/c.w,c.bound.height/c.w,b.centre,b.lower,b.upper,b.dx,b.dy,
    lo,hi,loMean/n,hiMean/n,total/n,b.centre-first,far.width,far.height,
    xmin,ymin,inside/n,moved/n,uncertain/n,xmax-xmin,ymax-ymin];
  const size=borderFields.length;
  if(quality)z.push(b.filled,b.qx,b.qy,mean/n,min,max,
    Math.sqrt(Math.max(0,sq/n-(mean/n)**2)),b.filled-mean/n,
    c.peak/(maxPower||1),Math.sqrt(Math.max(0,n*p2/(peak**2||1)-1)),sum/(peak||1),
    frac/n,b.filled-old);
  if(z.length!==size+(quality?borderPower.length:0))throw Error('Boundary schema mismatch');
  return z;
}
