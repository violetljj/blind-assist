// Causal matched responses for the 6 x 3 x 32 weak-return window.
// Coordinates: chest x right, y up, s forward (cm), seconds and degrees.
import {basis} from '../sweep/optical.mjs';

const W=6,H=3,B=32,FIRST=16,N=W*H,STEP=Math.tan(Math.PI/8)/4;
const CM=299792458*1e-7*.25/2;
const zones=Array.from({length:N},(_,i)=>{
  const col=1+i%W,row=1+Math.floor(i/W);
  const u=(col-3.5)*STEP,v=(3.5-row)*STEP;
  return {z:row*8+col,u,v,scale:CM/Math.hypot(1,u,v)};
});
// Same short pulse kernel as filament/weak, but renormalise at the
// actual boundaries of the small packet. No padding from outside.
const kernel=[1,3,6,8,6,3,1];
const filters=Array.from({length:B},(_,k)=>{
  const lo=Math.max(0,k-3),hi=Math.min(B-1,k+3);
  let sum=0,sq=0;
  for(let j=lo;j<=hi;j++){
    const v=kernel[j-k+3];sum+=v;sq+=v*v;
  }
  return {lo,hi,a:sum/sq,b:sum*sum/sq};
});
function filter(obs,ambient,dest){
  for(let k=0;k<B;k++){
    const {lo,hi,a,b}=filters[k],base=Math.sqrt(b*ambient+.375);
    for(let z=0;z<N;z++){
      const i=z*B;
      let sum=0;
      for(let j=lo;j<=hi;j++)sum+=kernel[j-k+3]*obs[i+j];
      dest[i+k]=2*(Math.sqrt(a*sum+.375)-base);
    }
  }
}

// Only this frame's positive excess counts determine the output range.
function peak(counts,ambient,i,k){
  let n=0,w=0,total=0;
  for(let j=Math.max(0,k-4);j<=Math.min(B-1,k+4);j++){
    const x=counts[i*B+j]-ambient;
    n+=x;
    if(x>0){w+=x;total+=x*(j+.5)}
  }
  if(n<=0||w<=0)return null;
  return {net:n,cm:(FIRST+total/w)*zones[i].scale};
}

// Interpolate measured mount orientation and position independently
// to the middle of each exposure slot. First frame has no prior pose.
function rays(profile,a,b){
  const blend=(p,q,u)=>q+(p-q)*u;
  const slots=Array.from({length:4},(_,slot)=>{
    const lag=Math.min(b.t,((3-slot)*(profile.exposure+1)+profile.exposure*.5)/1000);
    const u=a?Math.min(1,lag/(b.t-a.t)):0;
    const get=k=>a?blend(a[k],b[k],u):b[k];
    return {t:b.t-lag,x:get('x'),y:get('y'),s:get('s'),
      R:basis({pitch:get('pitch'),yaw:get('yaw'),roll:get('roll')})};
  });
  return zones.map(({z,u,v,scale})=>{
    const {t,x,y,s,R:[r,h,f]}=slots[profile.slots[z]];
    const fx=f[0]+u*r[0]+v*h[0],fy=f[1]+u*r[1]+v*h[1],fz=f[2]+u*r[2]+v*h[2];
    return {t,x,y,s,fx,fy,fz,rx:fx/fz,ry:fy/fz,inv:1/(fz*scale)};
  });
}

// Keep a strong primary surface, including the face of a bright
// background, from lending its history to a neighbouring weak peak.
function evidence(frame,i,d){
  const bin=d*frame.rays[i].inv-FIRST-.5;
  const main=frame.main[i];
  if(main&&main-(bin+FIRST+.5)*zones[i].scale<22)return -Infinity;
  if(!(bin>=0&&bin<B-1))return -Infinity;
  const k=Math.floor(bin),u=bin-k,off=i*B+k,s=frame.response;
  return Math.min(4,s[off]+u*(s[off+1]-s[off]));
}
const shift=(a,b,d,dv)=>d+(a.s-b.s)+(a.t-b.t)*dv;

// Project a target at the current peak into a past frame. Visit at
// most one zone per column on the same approximately horizontal rod.
function project(frame,a,along,x,y,dv,grid){
  let first=-1,best=Infinity;
  for(let col=0;col<W;col++){
    let miss=Infinity,hit=-Infinity,offset=Infinity;
    for(let i=col;i<N;i+=W){
      const b=frame.rays[i],d=shift(a,b,along,dv);
      if(!(d>0))continue;
      const dy=Math.abs(b.y+b.ry*d-y)/(STEP*d);
      if(dy>=miss||dy>.88)continue;
      miss=dy;
      offset=Math.abs(b.x+b.rx*d-x)/(STEP*d);
      hit=evidence(frame,i,d);
    }
    if(offset<best){first=col;best=offset}
    grid[col]=hit;
  }
  return best<.82?first:-1;
}


// Compare contiguous two- and three-column strips over each prefix of
// the available history. Apply one velocity correction to all slots
// and all frames in a hypothesis. Early evidence can fire immediately.
function coherent(history,a,q,k,i,threshold,grid,corrections){
  const now=history[0],d=(FIRST+k+.5)*zones[i].scale;
  const along=d*a.fz,x=a.x+q.cm*a.fx,y=a.y+q.cm*a.fy;
  const own=Math.min(4,now.response[i*B+k]);
  let best=-Infinity;
  if(along<=0)return best;
  for(const dv of corrections){
    let ownSum=0,left=0,right=0,left2=0,right2=0;
    for(let j=0;j<history.length;j++){
      const frame=history[j],c=project(frame,a,along,x,y,dv,grid);
      if(c<0||j===0&&c!==i%W)break;
      const mid=j===0?own:grid[c];
      if(mid===-Infinity)break;
      ownSum+=mid;
      const l=c>0?grid[c-1]:-Infinity,r=c<W-1?grid[c+1]:-Infinity;
      left+=l;right+=r;
      left2+=c>1?grid[c-2]:-Infinity;
      right2+=c<W-2?grid[c+2]:-Infinity;
      if(j===0&&Math.max(left,right)<.5)break;
      const unit=Math.sqrt(j+1);
      if(ownSum<2.4*unit||Math.max(left,right)<1.9*unit)continue;
      const two=(ownSum+Math.max(left,right))/(unit*Math.SQRT2);
      const aLeft=left>1.9*unit?left+left2:-Infinity;
      const aRight=right>1.9*unit?right+right2:-Infinity;
      const centre=left+right;
      const three=(ownSum+Math.max(aLeft,aRight,centre))/(unit*Math.sqrt(3));
      const score=Math.max(two,three);
      if(score>=threshold&&score>best)best=score;
    }
  }
  return best;
}
export function tracks(profile,{frames=4,threshold=5.4,spread=40}={}){
  const {slots,hz,exposure}=profile;
  if(!Number.isInteger(frames)||frames<1||frames>6||!(threshold>0&&Number.isFinite(threshold))||
    !Number.isFinite(spread)||spread<0||spread>100||
    slots?.length!==64||!slots.every(x=>Number.isInteger(x)&&x>=0&&x<4)||
    !(hz>0&&hz<=15)||!(exposure>0&&4*exposure+3<1000/hz))throw Error('Invalid trajectory reader');
  const history=[],grid=new Float64Array(W),corrections=spread?[0,-spread,spread]:[0];
  return ({t,depth,counts,ambient,pose,attitude})=>{
    const last=history[0];
    const {pitch,yaw,roll}=attitude,{s,x=0,duck=0}=pose;
    if(![t,s,x,duck,pitch,yaw,roll,ambient].every(Number.isFinite)||t<0||last&&t<=last.t||
      ambient<0||depth?.length!==64||counts?.length!==N*B)throw Error('Invalid trajectory input');
    for(const v of counts)if(!Number.isFinite(v)||v<0)throw Error('Bad count');
    for(const d of depth)if(!Number.isFinite(d)||d<0)throw Error('Bad depth');
    const previous=last&&t-last.t<=1.5/hz?last:null;
    if(!previous)history.length=0;
    const current={t,s,x,y:-duck,pitch,yaw,roll};
    // Recycle the oldest response; never retain an input buffer. Even
    // frames=1 keeps the preceding attitude for exposure deskew.
    const response=history.length>=frames?history.pop().response:new Float32Array(N*B);
    filter(counts,ambient,response);
    history.unshift({...current,response,main:zones.map(({z})=>depth[z]),
      rays:rays(profile,previous,current)});
    const out=[];
    for(let i=0;i<N;i++){
      const {z}=zones[i],a=history[0].rays[i];
      let best=null,score=-Infinity;
      for(let k=1;k<B-1;k++){
        const j=i*B+k,m=response[j];
        if(m<1.3||m<=response[j-1]||m<response[j+1])continue;
        const q=peak(counts,ambient,i,k);
        if(!q||depth[z]&&depth[z]-q.cm<60)continue;
        const v=coherent(history,a,q,k,i,threshold,grid,corrections);
        if(v>score){score=v;best=q}
      }
      if(best)out.push(z,best.cm,best.net);
    }
    return out;
  };
}
