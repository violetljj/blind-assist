// The filter sees only synchronized head and chest 100 Hz six-axis readings.
// No head position, body path, oscillator parameters or true mounting angles.
import {neckRig,hardware,arm,HZ,DT,G} from './neck-rig.mjs';

const dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
const clamp=v=>v===0?0:Math.max(-13,Math.min(13,v));
const length=22; // nominal lateral pivot length in cm, not anatomical truth

// Integrate the two relevant rows of R via Rodrigues in the local frame.
function turn(row,x,y,s){
  const a=row[0],b=row[1],c=row[2];
  const dx=b*s-c*y,dy=c*x-a*s,dz=a*y-b*x;
  const q=x*x+y*y+s*s,si=1-q/6+q*q/120,co=.5-q/24+q*q/720;
  row[0]=a+dx*si+(dy*s-dz*y)*co;
  row[1]=b+dy*si+(dz*x-dx*s)*co;
  row[2]=c+dz*si+(dx*y-dy*x)*co;
}

// Sphere centre from arbitrary static gravity vectors with equal magnitude.
// Unknown orientations cancel on subtracting the mean quadratic equation.
export function biasFit(means){
  if(!means||means.length<6)return null;
  const n=means.length,m=[0,0,0];
  for(const z of means)for(let j=0;j<3;j++)m[j]+=z[j]/n;
  const A=Array.from({length:3},()=>[0,0,0,0]);
  for(const z of means){
    for(let i=0;i<3;i++){
      const d=z[i]-m[i];
      for(let j=0;j<3;j++)A[i][j]+=d*(z[j]-m[j]);
      A[i][3]+=d*dot(z,z)/2;
    }
  }
  for(let i=0;i<3;i++){
    const v=A[i][i];
    if(!(v>.2))return null;
    for(let j=i;j<4;j++)A[i][j]/=v;
    for(let k=0;k<3;k++)if(i!==k){
      const a=A[k][i];
      for(let j=i;j<4;j++)A[k][j]-=a*A[i][j];
    }
  }
  if(A.some(row=>!Number.isFinite(row[3])||Math.abs(row[3])>.05))return null;
  return A.map(r=>r[3]);
}

function unit(sample,intervalGyro){
  const mean=[0,0,0,0,0,0];
  for(let k=-HZ;k<0;k++){
    const z=sample(k);
    for(let i=0;i<6;i++)mean[i]+=z[i]/HZ;
  }
  const h=Math.hypot(mean[0],mean[1]),g=Math.hypot(h,mean[2]);
  if(!(h>.25&&g>.75&&g<1.25))throw Error('Expected upright stationary calibration');
  const right=[mean[1]/h,-mean[0]/h,0],up=mean.slice(0,3).map(a=>a/g);
  const roll=Math.atan2(mean[0],mean[1]),origin=dot(right,arm);
  let x=0,y=0,s=0;
  return {
    read(k){
      const z=sample(k),u=(z[3]-mean[3])*DT,v=(z[4]-mean[4])*DT,w=(z[5]-mean[5])*DT;
      // The head rate represents the interval ending at this sample.
      // The existing chest IMU represents an instantaneous angular rate.
      const i=intervalGyro?u:(u+x)/2,j=intervalGyro?v:(v+y)/2,l=intervalGyro?w:(w+s)/2;
      turn(right,i,j,l);
      if(intervalGyro)turn(up,i,j,l);
      x=u;y=v;s=w;
      return G*dot(right,z);
    },
    angle:()=>-length*Math.sin(Math.atan2(up[0],up[1])-roll),
    lever:()=>dot(right,arm)-origin
  };
}

// Measure the prominence of a velocity maximum/minimum over a short
// interval. Drift and constant velocity do not form a peak. The aperture
// is retrospective: the current report can update an earlier event but
// cannot move an observation back in time. Slow slides may go undetected.
function excursions(){
  const displacement=new Float64Array(16),velocity=new Float64Array(32);
  let x=0,start=-Infinity,best=0,base=0;
  return (k,z)=>{
    const c=(z-displacement[(k-10)&15])/.10;
    displacement[k&15]=z;
    const a=velocity[(k-28)&31],b=velocity[(k-14)&31];
    velocity[k&31]=c;
    const strength=Math.max(Math.min(b-a,b-c),Math.min(a-b,c-b));
    if(strength>10){
      if(k-start>40){base=x;start=k;best=0}
      if(strength>best){best=strength;x=clamp(base+.27*(b-.5*(a+c)))}
    }
    return x;
  };
}

function combine(angle,delta){
  if(Math.abs(angle)<Math.max(2,.60*Math.abs(delta)))return delta;
  return angle*delta>0?(angle+delta)/2:angle;
}

// Short development walks only. Assume a neutral head at calibration.
// Absolute initial translation cannot be recovered by this rig.
export function neckReader({head,chest,means},name='normal',calibrated=false){
  if(!Object.hasOwn(hardware,name))throw Error('Bad IMU profile');
  const {delay,hz}=hardware[name];
  const fix=calibrated?biasFit(means):null;
  if(calibrated&&!fix)throw Error('Invalid calibration');
  const track=excursions();
  const a=unit(fix?k=>{
    const z=head(k).slice();
    for(let j=0;j<3;j++)z[j]-=fix[j];
    return z;
  }:head,true),b=unit(chest,false);
  let k=-1,when=-Infinity,lever=0,angle=0,v=0,d=0;
  let bias=0,x=0,delta=0;
  return t=>{
    if(!Number.isFinite(t)||t<0||t<when)throw Error('Invalid reporting time');
    when=t;
    const until=Math.floor((t-delay)*hz+1e-8)/hz;
    while((k+1)/HZ+.008<=until+1e-9){
      k++;
      v+=(a.read(k)-b.read(k))*DT;
      d+=v*DT;
      const before=lever;
      lever=a.lever();angle=a.angle();
      delta=track(k,d-lever);
      const speed=v-(lever-before)*HZ;
      const diff=speed-bias;
      bias+=.02*diff/(1+(diff/7)**2);
      x=clamp(x+(speed-bias)*DT);
    }
    const estimate=clamp(angle);
    return {angle:estimate,delta,fused:combine(estimate,delta),
      drift:x,open:clamp(d-lever),raw:d,lever,index:k};
  };
}

export function neckTrace(poses,seed,profile={}){
  const read=neckReader(neckRig(poses,seed,profile),profile.name,profile.calibrated);
  const angle=[],delta=[],fused=[],drift=[],open=[],raw=[],lever=[];
  for(const {t} of poses){
    const z=read(t);
    angle.push(z.angle);delta.push(z.delta);fused.push(z.fused);
    drift.push(z.drift);open.push(z.open);raw.push(z.raw);lever.push(z.lever);
  }
  return {angle,delta,fused,drift,open,raw,lever};
}
export const neck=(poses,seed,profile)=>neckTrace(poses,seed,profile).angle;
export const neckDelta=(poses,seed,profile)=>neckTrace(poses,seed,profile).delta;
export const neckFused=(poses,seed,profile)=>neckTrace(poses,seed,profile).fused;
