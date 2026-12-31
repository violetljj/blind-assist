// Horizontal line pooling in the 6 x 3 x 32 trim window. No external
// observations, target identity, true geometry, speed or future packets.
import {basis} from '../sweep/optical.mjs';

const W=6,H=3,B=32,LO=16,N=W*H;
const cm=299792458*1e-7*.25/2,step=Math.tan(Math.PI/8)/4;
const zones=Array.from({length:N},(_,i)=>{
  const z=9+(i%W)+8*Math.floor(i/W);
  const u=(z%8-3.5)*step,v=(3.5-(z>>3))*step;
  return {z,u,v,scale:cm/Math.hypot(1,u,v)};
});
const spans=Array.from({length:W},(_,x)=>{
  const out=[];
  for(const width of [2,3])for(let start=x-width+1;start<=x;start++)
    if(start>=0&&start+width<=W)out.push({start,width});
  return out;
});
const speeds=[80,120,160]; // cm/s, always the same bank
function packet(){
  return {t:0,map:new Float32Array(N*B),forward:new Float32Array(N),up:new Float32Array(N)};
}
function fill(f,t,counts,bg,[R,U,F]){
  f.t=t;
  const base=Math.sqrt(bg*784/156+.375);
  for(let a=0;a<N;a++){
    const {u,v,scale}=zones[a];
    f.forward[a]=scale*(F[2]+R[2]*u+U[2]*v);
    f.up[a]=scale*(F[1]+R[1]*u+U[1]*v);
    for(let i=3;i<B-3;i++){
      const k=a*B+i;
      const w=8*counts[k]+6*(counts[k-1]+counts[k+1])+3*(counts[k-2]+counts[k+2])+
        counts[k-3]+counts[k+3];
      f.map[k]=2*(Math.sqrt(w*28/156+.375)-base);
    }
  }
}

// Sample the seven-bin matched filter at the same forward distance in
// another cell. Leave incomplete filter windows out of the calculation.
function at(f,a,d){
  const q=d/f.forward[a]-LO-.5;
  if(!(q>=3&&q<=B-4))return -Infinity;
  const j=Math.floor(q),k=a*B+j;
  return Math.min(4,f.map[k]+(q-j)*(f.map[k+1]-f.map[k]));
}

// frames is a maximum. A shorter contiguous prefix can already pass,
// without delaying an alert to collect the rest of a window.
export function pooling(profile,{frames=3,cut=5}={}){
  const {slots,exposure,hz}=profile;
  if(!Number.isInteger(frames)||frames<1||frames>4||!(cut>0&&Number.isFinite(cut))||
     !Number.isFinite(hz)||hz<=0||!Number.isFinite(exposure)||exposure<=0||
     slots?.length!==64||!slots.every(x=>Number.isInteger(x)&&x>=0&&x<=3))
    throw Error('Bad pooling configuration');
  const lag=Float32Array.from(zones,({z})=>((3-slots[z])*(exposure+1)+exposure/2)/1000);
  const history=Array.from({length:frames},packet);
  const scratch=new Float32Array(frames*W),weight=new Float32Array(frames);
  let size=0,last=-Infinity;

  // At each age choose the row closest to the current putative line
  // height. One row for all columns, chosen geometrically before scoring.
  function pool(a,i){
    const now=history[0],col=a%W,base=a-col;
    const distance=(i+LO+.5)*now.forward[a],height=(i+LO+.5)*now.up[a];
    if(distance<=0)return 0;
    let best=0;
    for(const v of speeds){
      let n=0;
      for(let h=0;h<size;h++){
        const f=history[h],d=distance+v*(now.t-f.t-Math.min(now.t,lag[a]));
        let row=base;
        if(h){
          let error=Infinity;
          for(let j=col;j<N;j+=W){
            if(f.forward[j]<=0)continue;
            const dy=Math.abs((d+v*Math.min(f.t,lag[j]))*f.up[j]/f.forward[j]-height);
            if(dy<error){error=dy;row=j-col}
          }
          if(error>Math.max(7,.09*d))break;
        }
        const k=h*W;
        for(let x=0;x<W;x++)scratch[k+x]=at(f,row+x,d+v*Math.min(f.t,lag[row+x]));
        weight[h]=h?Math.min(1,(distance/(d+v*Math.min(f.t,lag[row+col])))**2):1;
        n++;
      }
      // First pool contiguous columns on each exposure. A solitary
      // bright spot cannot make a line when the neighbouring cell is empty.
      for(const {start,width} of spans[col]){
        let first=0,power=0,line=0,own=0;
        for(let h=0;h<n;h++){
          const k=h*W,w=weight[h];
          let sum=0,min=Infinity;
          for(let j=k+start;j<k+start+width;j++){
            const value=scratch[j];
            sum+=value;min=Math.min(min,value);
          }
          // Break on a much brighter historical return (often an overhang
          // behind the rod). Require persistence at the candidate column too.
          if(!h)first=sum;
          if(min<.2||sum<1.7*Math.sqrt(width)||sum>1.25*first||
             scratch[k+col]<.5||scratch[k+col]*width<.3*sum)break;
          power+=w*w;line+=sum*w;own+=scratch[k+col]*w;
          if(own<2.5*Math.sqrt(power))continue;
          const score=line/Math.sqrt(width*power);
          if(score>best)best=score;
        }
      }
    }
    return best;
  }

  return ({t,depth,counts,ambient,attitude={}})=>{
    if(!Number.isFinite(t)||t<0||t<=last||depth?.length!==64||counts?.length!==N*B||
       !(ambient>=0&&Number.isFinite(ambient)))throw Error('Bad pooling input');
    for(const n of counts)if(!(n>=0&&Number.isFinite(n)))throw Error('Bad pooling count');
    for(const d of depth)if(!(d>=0&&Number.isFinite(d)))throw Error('Bad pooling depth');
    const angles=basis(attitude);
    if(t-last>1.25/hz)size=0;
    const now=history.pop();
    fill(now,t,counts,ambient,angles);
    history.unshift(now);
    size=Math.min(frames,size+1);last=t;
    const out=[];
    for(let a=0;a<N;a++){
      const {z,scale}=zones[a];
      let top=0,d=0,net=0;
      for(let i=4;i<B-4;i++){
        const k=a*B+i,r=now.map[k];
        if(r<1.35||r<=now.map[k-1]||r<now.map[k+1])continue;
        // A line only validates a present local maximum. The actual
        // distance and strength come from this cell on this exposure.
        let sum=0,mass=0,moment=0;
        for(let j=-4;j<=4;j++){
          const e=counts[k+j]-ambient;
          sum+=e;
          if(e>0){mass+=e;moment+=e*j}
        }
        if(sum<=0||!mass)continue;
        const cm=(LO+i+.5+moment/mass)*scale;
        if(depth[z]&&depth[z]-cm<60)continue;
        const score=pool(a,i);
        if(score<cut||score<=top)continue;
        top=score;net=sum;d=cm;
      }
      if(top)out.push(z,d,net);
    }
    return out;
  };
}
