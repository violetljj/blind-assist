// Read only a grouped 24-zone histogram. Compare common physical
// support at 1:1, 2:1, 4:1 and 8:1. Never form pseudo-fine photon counts.
import {weakWindow,compactSize} from './weak.mjs';
const available=[1,2,4,8];
const first=8,zones=24,start=16,width=40,step=Math.tan(Math.PI/8)/4;
const cm=Float64Array.from({length:zones},(_,i)=>
  299792458*1e-7*.25/2/Math.hypot(1,(i%8-3.5)*step,((i>>3)+1-3.5)*step));

export function packetSize(merge){
  if(!available.includes(merge))throw Error('Unknown merge');
  return zones*(width/merge);
}

export function combine(full,merge){
  const bins=new Float64Array(packetSize(merge));
  if(full?.length!==compactSize)throw Error('Wrong full tile');
  let j=0;
  for(let i=0;i<zones;i++){
    let pos=i*(weakWindow.hi-weakWindow.lo)+start-weakWindow.lo;
    for(let g=0;g<width;g+=merge){
      let sum=0;
      for(let k=0;k<merge;k++){
        const v=full[pos++];
        if(!(Number.isFinite(v)&&v>=0))throw Error('Invalid count');
        sum+=v;
      }
      bins[j++]=sum;
    }
  }
  return bins;
}

// Precompute a forward model of the observed shape in each grouped
// cell, not a deconvolution. Use a fixed 250 ps hypothesis grid even
// when the received cells are larger. One table shared across routes.
const cache=new Map();
function table(merge){
  if(cache.has(merge))return cache.get(merge);
  const m=width/merge;
  const values=[];
  for(let k=0;k<width;k++){
    const weights=new Float64Array(m);
    let sum=0,squares=0,lo=m,hi=0;
    for(let i=0;i<m;i++){
      for(let a=0;a<8*merge;a++){
        const d=i*merge+(a+.5)/8-(k+.5);
        if(Math.abs(d)<7)weights[i]+=Math.exp(-.5*(d*.25/.38)**2);
      }
      if(weights[i]>0){lo=Math.min(lo,i);hi=i+1}
      sum+=weights[i];squares+=weights[i]*weights[i];
    }
    values.push({lo,hi,w:weights.map(a=>a*sum/squares),mass:sum*sum/squares});
  }
  cache.set(merge,values);
  return values;
}

export function groupedReader({slots,exposure=22},merge){
  const size=packetSize(merge),m=width/merge,templates=table(merge);
  const lag=Float64Array.from({length:zones},(_,i)=>
    slots?(3-slots[i+first])*(exposure+1)*.12:0);
  let now=new Float32Array(zones*width),before=now.slice(),last=-Infinity;
  function slice(values,i,d){
    const k=Math.floor((d+lag[i])/cm[i])-start;
    return k<3||k>=width-3?-Infinity:values[i*width+k];
  }
  function support(i,k,dt){
    const own=now[i*width+k],d=(k+start+.5)*cm[i]-lag[i];
    let tier=0;
    for(const dir of [1,-1]){
      let sum=Math.min(4.8,own);
      for(let a=1;a<=3;a++){
        const j=i+dir*a;
        if((i>>3)!==(j>>3))break;
        const adjacent=slice(now,j,d);
        if(adjacent<1.5)break;
        sum+=Math.min(4.8,adjacent);
        const n=a+1;
        if(own>=2.8&&sum>=5.9*Math.sqrt(n))return 2;
        if(tier||dt>.11||sum<3.7*Math.sqrt(n))continue;
        for(const shift of [-8,0,8]){
          const b=i+shift;
          if(b<0||b>=zones)continue;
          let old=0;
          for(let c=0;c<n;c++){
            const value=slice(before,b+dir*c,d+120*dt);
            if(value<.5){old=-Infinity;break}
            old+=Math.min(4.8,value);
          }
          if(old>=3.5*Math.sqrt(n)&&sum+old>=6.5*Math.sqrt(2*n)){tier=1;break}
        }
      }
    }
    return tier;
  }
  return ({t,depth,bins,background})=>{
    if(!Number.isFinite(t)||t<0||t<=last||depth?.length!==64||bins?.length!==size||
       !Number.isFinite(background)||background<0)throw Error('Bad combined packet');
    for(const n of bins)if(!Number.isFinite(n)||n<0)throw Error('Bad count');
    for(const d of depth)if(!Number.isFinite(d)||d<0||d>500)throw Error('Bad main depth');
    const floor=Float64Array.from(templates,v=>Math.sqrt(v.mass*background+.375));
    for(let i=0;i<zones;i++){
      const p=m*i;
      for(let k=3;k<width-3;k++){
        const {w,lo,hi}=templates[k];
        let raw=0;
        for(let j=lo;j<hi;j++)raw+=bins[p+j]*w[j];
        now[i*width+k]=2*(Math.sqrt(raw+.375)-floor[k]);
      }
    }
    const extra=[];
    for(let i=0;i<zones;i++){
      const z=first+i;
      let peak=null,tier=0,value=0;
      for(let k=4;k<width-4;k++){
        const a=i*width+k,v=now[a];
        if(v<2.35)continue;
        // At 8:1, a strong return split across a boundary can create
        // small ripples in the matched response. Demand a maximum over
        // a full received cell BEFORE masking a nearby main return.
        let local=true;
        for(let j=1;j<=merge;j++){
          if(k-j>=3&&v<=now[a-j]||k+j<width-3&&v<now[a+j]){
            local=false;break;
          }
        }
        if(!local)continue;
        const d=(start+k+.5)*cm[i];
        if(depth[z]&&depth[z]-d<60)continue;
        const level=support(i,k,t-last);
        if(!level||level<tier||level===tier&&v<=value)continue;
        const {mass}=templates[k],b=background*mass;
        const net=(v*.5+Math.sqrt(b+.375))**2-(b+.375);
        peak=[z,d,net];tier=level;value=v;
      }
      if(peak)extra.push(...peak);
    }
    [before,now]=[now,before];last=t;
    return extra;
  };
}
