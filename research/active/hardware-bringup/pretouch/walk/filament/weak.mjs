// Optional access to the same detected counts as the normal readout.
// No ideal photons, geometry, true poses, motion program or target labels.
import {createOptical} from '../sweep/optical.mjs';

const Z=64,N=120,CM=299792458*1e-7*.25/2;
const TAN=Math.tan(Math.PI/8),RATE=120;
const scale=Float64Array.from({length:Z},(_,z)=>
  CM/Math.hypot(1,((z%8+.5)/4-1)*TAN,(1-((z>>3)+.5)/4)*TAN));
const full={lo:0,hi:N,first:0,end:Z};
export const weakWindow=Object.freeze({lo:15,hi:61,first:8,end:32});

function local(counts,bg,z,i){
  let sum=0,m=0,w=0;
  const l=Math.max(0,i-4),h=Math.min(N-1,i+4);
  for(let j=l;j<=h;j++){
    const n=counts[z*N+j],a=Math.max(0,n-bg);
    sum+=n;m+=a*(j+.5);w+=a;
  }
  const net=sum-bg*(h-l+1);
  if(net<=0||!w)return null;
  const d=m/w;
  if(d*CM<25||d*CM>400)return null;
  return {cm:d*scale[z],net,snr:net/Math.sqrt(Math.max(1,sum))};
}
function add(list,z,q){
  list.push(z,Math.fround(q.cm),Math.fround(q.net));
}

function makeReadout({slots,exposure=15},window){
  const {lo,hi,first,end}=window,complete=window===full;
  const lag=Float64Array.from({length:Z},(_,z)=>
    slots?(3-slots[z])*(exposure+1)*RATE/1000:0);
  let last=-Infinity,prior=new Float32Array(Z*N),now=new Float32Array(Z*N);

  // Same axial slice. Fixed speed only for slot skew and one preceding
  // integration. Never optimise the shift against the true trajectory.
  function at(grid,z,d){
    if(z<first||z>=end)return -Infinity;
    const k=Math.floor((d+lag[z])/scale[z]);
    return k<lo+3||k>=hi-3?-Infinity:grid[z*N+k];
  }
  // Each local maximum must stand on its own. Clip adjacent evidence so
  // a strong surface cannot unilaterally promote its empty neighbour.
  function stripe(z,i,dt){
    const own=now[z*N+i],d=(i+.5)*scale[z]-lag[z];
    let tier=0;
    for(const side of [-1,1]){
      const limit=Math.min(3,side<0?z%8:7-z%8);
      let sum=Math.min(4.8,own);
      for(let j=1;j<=limit;j++){
        const v=at(now,z+side*j,d);
        if(v<1.5)break;
        sum+=Math.min(4.8,v);
        const n=j+1;
        if(own>=2.8&&sum>=5.9*Math.sqrt(n))return 2;
        if(tier||dt<=0||dt>.11||sum<3.7*Math.sqrt(n))continue;
        // The endpoints of a contiguous segment must match across
        // consecutive exposures. Allow the whole segment to shift one row.
        const old=d+RATE*dt;
        for(const row of [-8,0,8]){
          let back=0;
          for(let k=0;k<n;k++){
            const a=at(prior,z+row+side*k,old);
            if(a<.5){back=-Infinity;break}
            back+=Math.min(4.8,a);
          }
          if(back>=3.5*Math.sqrt(n)&&sum+back>=6.5*Math.sqrt(2*n)){
            tier=1;break;
          }
        }
      }
    }
    return tier;
  }
  return (t,depth,counts,bg,low,line,track)=>{
    // Approximate variance stabilisation with a symmetric 7-bin filter.
    // Under independent Poisson background, sum(w)=28, sum(w^2)=156.
    const base=Math.sqrt(bg*28*28/156+.375);
    for(let z=first;z<end;z++){
      const off=z*N;
      let peak=0,best=-Infinity;
      for(let j=lo;j<hi;j++){
        const k=off+j;
        if(complete&&!depth[z]){
          // Original dominant-bin search. Only the acceptance SNR changes.
          const raw=counts[k]*3+2*((j?counts[k-1]:0)+(j<N-1?counts[k+1]:0))+
            (j>=2?counts[k-2]:0)+(j<N-2?counts[k+2]:0);
          if(raw>best){peak=j;best=raw}
        }
        if(j<lo+3||j>=hi-3)continue;
        const v=8*counts[k]+6*(counts[k-1]+counts[k+1])+3*(counts[k-2]+counts[k+2])+
          counts[k-3]+counts[k+3];
        now[k]=2*(Math.sqrt(v*28/156+.375)-base);
      }
      if(complete&&!depth[z]){
        const q=local(counts,bg,z,peak);
        if(q&&q.snr>=3.5)add(low,z,q);
      }
    }
    // Both adjacent filtered samples and all 9 centroid bins are inside
    // the acquisition window. Nothing outside it can select a peak.
    const dt=t-last;
    for(let z=first;z<end;z++){
      const off=z*N;
      let a=null,b=null,ra=0,rb=0;
      for(let i=Math.max(6,lo+4);i<Math.min(108,hi-4);i++){
        const k=off+i,v=now[k];
        if(v<2.35||v<=now[k-1]||v<now[k+1])continue;
        const tier=stripe(z,i,dt);
        if(!tier)continue;
        const q=local(counts,bg,z,i);
        if(!q||depth[z]&&depth[z]-q.cm<60)continue;
        if(tier===2&&v>ra){ra=v;a=q}
        if(tier===1&&v>rb){rb=v;b=q}
      }
      if(a&&line)add(line,z,a);
      if(a||b)add(track,z,a??b);
    }
    last=t;
    const tmp=prior;prior=now;now=tmp;
  };
}

// One reader per route. The two paths share only calibration and their
// observations. One sees all counts, the other just 24 zones × 46 bins.
export function weakReader(cfg={}){
  const all=makeReadout(cfg,full),crop=makeReadout(cfg,weakWindow);
  return (t,depth,counts,bg)=>{
    if(!Number.isFinite(t)||depth?.length!==Z||counts?.length!==Z*N||!(bg>=0&&Number.isFinite(bg)))
      throw RangeError('Bad weak readout');
    const low=[],line=[],track=[],window=[];
    all(t,depth,counts,bg,low,line,track);
    crop(t,depth,counts,bg,null,null,window);
    return {low,line,track,window};
  };
}

export function createWeak(cfg,objects){
  let counts,bg;
  const read=weakReader(cfg);
  const sensor=createOptical(cfg,objects,(bins,background)=>{counts=bins;bg=background});
  return (camera,index,samples)=>{
    const raw=sensor(camera,index,samples);
    raw.weak=read(raw.t,raw.depth,counts,bg);
    return raw;
  };
}

// Extra triples are [zone, measured local axial depth, net count].
// Use this as a single-return view. Secondary fields belong to the original
// observation and must not count as independent support for the substitute.
export function mergeWeak(raw,name){
  if(!['low','line','track','window'].includes(name)||!raw.weak?.[name])
    throw Error('Unknown weak readout '+name);
  const list=raw.weak[name];
  const depth=raw.depth.slice(),signal=raw.signal?.slice();
  for(let i=0;i<list.length;i+=3){
    const z=list[i];
    depth[z]=list[i+1];
    if(signal)signal[z]=list[i+2];
  }
  return {...raw,depth,...(signal?{signal}:{})};
}
