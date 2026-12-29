// Oscillatory lens motion, not absolute inertial navigation. See SHIFT.md.
// This module receives only samples in the format used by imu.mjs.
import {estimator} from './imu.mjs';

const RAD=Math.PI/180,G=980.665,RATE=100,DT=1/RATE,LAG=.008;
const MASK=255; // max 160 lag + 80 comparison samples
const ramp=(k,a,b)=>Math.max(0,Math.min(1,(k-a)/(b-a)));
const mix=(a,b,w)=>a+(b-a)*w;

// Interpolate the two consecutive *delivery* predictions at measurement
// time, without looking beyond the newest sample's arrival. Small angles.
function acceleration(before,now,z,gravity){
  const w=1-LAG*RATE;
  const p=RAD*mix(before.pitch,now.pitch,w),r=RAD*mix(before.roll,now.roll,w);
  const y=RAD*mix(before.yaw,now.yaw,w);
  const cp=Math.cos(p),sp=Math.sin(p),cr=Math.cos(r),sr=Math.sin(r);
  const cy=Math.cos(y),sy=Math.sin(y);
  const x=cr*z[0]-sr*z[1],up=sr*z[0]+cr*z[1],s=cp*z[2]-sp*up;
  return [G*(cy*x+sy*s),G*(cp*up+sp*z[2]-gravity),G*(cy*s-sy*x)];
}

// Find stride period from local gyro autocorrelation. At startup try a
// mirrored half-stride (roll and yaw reverse, pitch roughly repeats).
function stride(k,gyro){
  const half=k<145,span=half?45:80,limit=Math.min(half?80:160,k-25);
  let score=.45,period=0;
  for(let lag=half?32:65;lag<=limit;lag++){
    let ab=0,aa=0,bb=0;
    for(let i=0;i<span&&i<=k-lag;i+=4){
      const a=gyro[(k-i)&MASK],b=gyro[(k-i-lag)&MASK];
      aa+=a[3];bb+=b[3];
      ab+=a[0]*b[0]+(half?-1:1)*(a[1]*b[1]+a[2]*b[2]);
    }
    const similarity=aa*bb>0?ab/Math.sqrt(aa*bb):0;
    if(similarity>score){score=similarity;period=half?2*lag:lag}
  }
  return period;
}

// Project one complete, trailing cycle of world acceleration onto the first
// four non-DC harmonics. A harmonic's displacement is -a / omega^2. Evaluate
// the fitted displacement at exposure time, not at the centre of the window.
function periodic(t,k,history,period){
  const d=[0,0,0];
  if(!period||k+1<period)return d;
  for(let h=1;h<=4;h++){
    const w=h*2*Math.PI/period,phase=w*(t*RATE-k);
    const step=Math.cos(w),unit=Math.sin(w),gain=-2/period/(w*RATE)**2;
    let c=Math.cos(phase)*gain,s=Math.sin(phase)*gain;
    for(let i=0;i<period;i++){
      const a=history[(k-i)&MASK];
      d[0]+=c*a[0];d[1]+=c*a[1];d[2]+=c*a[2];
      const old=c;
      c=old*step-s*unit;s=s*step+old*unit;
    }
  }
  return d;
}

export function shift(sample){
  const mean=[0,0,0,0,0,0],acc=new Array(MASK+1),gyro=new Array(MASK+1);
  const d=[0,0,0],v=[0,0,0];
  let z;
  // Tap the exact stream consumed by the unmodified attitude estimator.
  const read=estimator(k=>{
    z=sample(k);
    if(k<0)for(let j=0;j<6;j++)mean[j]+=z[j]/RATE;
    return z;
  });
  const gravity=Math.hypot(mean[0],mean[1],mean[2]);
  let k=-1,before=read(0),period=0,energy=0;
  return t=>{
    if(!Number.isFinite(t)||t<0)throw RangeError('Expected nonnegative IMU time');
    while((k+1)/RATE+LAG<=t){
      k++;
      const now=read(k/RATE+LAG);
      const a=acc[k&MASK]=acceleration(before,now,z,gravity);
      before=now;
      const x=z[3]-mean[3],y=z[4]-mean[4],s=z[5]-mean[5],power=x*x+y*y+s*s;
      gyro[k&MASK]=[x,y,s,power];
      energy+=power-(k>=20?gyro[(k-20)&MASK][3]:0);
      if(k>=70&&k%5===0)period=stride(k,gyro);
      // Only trust the initial zero-velocity integration for a short time.
      if(k>0&&k<=140){
        for(let j=0;j<3;j++){
          const dv=.5*DT*(a[j]+acc[(k-1)&MASK][j]);
          d[j]+=(v[j]+dv*.5)*DT;
          v[j]+=dv;
        }
      }
    }
    const q=read(t);
    if(energy<20*RAD*RAD)return {...q,dx:0,dy:0,ds:0};
    const lag=t-k/RATE,full=periodic(t,k,acc,period);
    const half=k<220?periodic(t,k,acc,Math.round(period/2)):full;
    // Lateral swing alternates feet; vertical/fore-aft motion can exploit
    // a shorter step window until we have about two seconds of observations.
    const early=j=>mix(d[j]+lag*v[j],half[j],ramp(k,70,95));
    return {...q,
      dx:mix(d[0]+lag*v[0],full[0],ramp(k,100,140)),
      dy:mix(early(1),full[1],ramp(k,175,220)),
      ds:mix(early(2),full[2],ramp(k,175,220))};
  };
}
