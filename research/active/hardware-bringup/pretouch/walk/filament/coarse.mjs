// Can five consecutive 8:1 sums retain useful distance evidence? Only
// 24 zones x 5 coarse cells, plus the ordinary range and background,
// cross this boundary. No per-fine-bin values or labels enter the reader.
import {compactSize,weakWindow} from './weak.mjs';

export const layout=Object.freeze({zone:8,zones:24,start:2,cells:5,merge:8});
const {zone,zones,start,cells,merge}=layout;
const width=299792458*1e-7*.25*merge/2;
const slope=Math.tan(Math.PI/8)/4;
const scale=Float64Array.from({length:64},(_,i)=>
  width/Math.hypot(1,(i%8-3.5)*slope,((i>>3)-3.5)*slope));

// Explicitly discard the fine cells outside [16,56). Sums are a model
// in equivalent photon counts, not an assertion about ULD normalization.
export function sumEight(band){
  if(band?.length!==compactSize)throw Error('Bad source band');
  const bins=new Float64Array(zones*cells);
  for(let j=0;j<zones;j++){
    let a=j*(weakWindow.hi-weakWindow.lo)+start*merge-weakWindow.lo;
    for(let k=0;k<cells;k++)for(let t=0;t<merge;t++){
      const value=band[a++];
      if(!Number.isFinite(value)||value<0)throw Error('Invalid fine cell');
      bins[j*cells+k]+=value;
    }
  }
  return bins;
}

// Optional alternative to a coarse midpoint. Use ONLY the partition of the
// measured return between a peak and its two neighbours. No prior on
// approach or target distance. Sample the assumed Gaussian response.
function shape(sigma){
  if(!(Number.isFinite(sigma)&&sigma>=.15&&sigma<=1))throw Error('Bad response width');
  const ratio=sigma/(.25*merge);
  return Array.from({length:33},(_,r)=>{
    const phase=r/32;
    const v=[-1,0,1].map(bin=>{
      let mass=0;
      for(let i=0;i<24;i++)mass+=Math.exp(-.5*((bin+(i+.5)/24-phase)/ratio)**2);
      return mass;
    });
    const n=Math.hypot(...v);
    return {phase,weights:v.map(x=>x/n)};
  });
}
function refine(bins,a,k,bg,kernel){
  // At either edge we do not know half of the profile.
  if(!k||k===cells-1)return .5;
  const l=bins[a-1]-bg,c=bins[a]-bg,r=bins[a+1]-bg;
  let max=-Infinity,phase=.5;
  for(const entry of kernel){
    const w=entry.weights,value=w[0]*l+w[1]*c+w[2]*r;
    if(value>max){max=value;phase=entry.phase}
  }
  return phase;
}

export function coarseReader({slots,exposure=22},sigma=.38){
  const kernel=shape(sigma);
  const lag=Float64Array.from({length:64},(_,z)=>
    slots?(3-slots[z])*(exposure+1)*.12:0);
  const peaks=new Array(zones);
  return ({depth,bins,background})=>{
    if(depth?.length!==64||bins?.length!==zones*cells||
      !Number.isFinite(background)||background<0)throw Error('Bad coarse input');
    for(const n of bins)if(!(n>=0&&Number.isFinite(n)))throw Error('Invalid coarse cell');
    for(const n of depth)if(!(n>=0&&n<=500))throw Error('Bad axial range');
    // Clip isolated bright returns. Demand a local maximum, then check
    // an adjacent run at a compatible axial depth on the same row.
    const base=Math.sqrt(background+.375);
    for(let j=0;j<zones;j++){
      const z=j+zone;
      let best=null;
      for(let k=0;k<cells;k++){
        const a=j*cells+k,top=bins[a];
        if(k&&top<=bins[a-1]||k+1<cells&&top<bins[a+1])continue;
        const score=2*(Math.sqrt(top+.375)-base);
        if(score<1.5||score<=(best?.score??0))continue;
        const mid=(start+k+.5)*scale[z];
        const cm=(start+k+refine(bins,a,k,background,kernel))*scale[z];
        if(depth[z]&&depth[z]-mid<60)continue;
        best={z,score,mid,cm,net:top-background,now:mid-lag[z]};
      }
      peaks[j]=best;
    }
    const mid=[],fit=[];
    for(let j=0;j<zones;j++){
      const p=peaks[j];
      if(!p||p.score<2.8)continue;
      let passed=false;
      for(const dir of [-1,1]){
        let sum=Math.min(4.8,p.score);
        for(let a=1;a<=3;a++){
          const i=j+dir*a,q=peaks[i];
          if(!q||(i>>3)!==(j>>3)||Math.abs(q.now-p.now)>16)break;
          sum+=Math.min(4.8,q.score);
          if(sum>=5.9*Math.sqrt(a+1)){passed=true;break}
        }
        if(passed)break;
      }
      if(!passed)continue;
      if(!depth[p.z]||depth[p.z]-p.mid>=60)mid.push(p.z,p.mid,p.net);
      if(!depth[p.z]||depth[p.z]-p.cm>=60)fit.push(p.z,p.cm,p.net);
    }
    return {mid,fit};
  };
}
