// Synthetic co-located six-axis IMU, not a datasheet fit. See IMU.md.
// Angles at the public boundary are degrees; x right, y up, s forward.
// Sensor vectors are [ax,ay,as,wx,wy,ws] in g and rad/s, in local axes.
const RAD=Math.PI/180, G=980.665, HZ=100, LAG=.008, DT=1/HZ;
const CORRECTION=1-Math.exp(-DT/2);

function uniform(seed){
  let state=seed|0;
  return ()=>{
    state=state+0x9e3779b9|0;
    let x=Math.imul(state^(state>>>16),0x21f0aaad);
    x=Math.imul(x^(x>>>15),0x735a2d97);
    return ((x^(x>>>15))>>>0)/4294967296;
  };
}

function normal(random){
  let spare=null;
  return ()=>{
    if(spare!==null){const x=spare;spare=null;return x}
    let u,v,r;
    do{
      u=2*random()-1;v=2*random()-1;r=u*u+v*v;
    }while(r===0||r>=1);
    const k=Math.sqrt(-2*Math.log(r)/r);
    spare=v*k;
    return u*k;
  };
}

// Two harmonics per channel, at integer multiples of stride frequency.
// [amplitude, harmonic, amplitude, harmonic], in degrees or cm.
const WAVES=[
  [1.9,2,.55,1], [1.6,1,.4,2], [2.2,1,.6,2],
  [1.2,1,.15,2], [.85,2,.1,4], [.38,2,.12,1]
];

export function inertialTrack(kind,seed,offset=0,glance=0){
  if(!['static','walk','rough'].includes(kind))throw RangeError('Unknown IMU motion');
  if(!Number.isInteger(seed)||!Number.isFinite(offset))throw RangeError('Bad IMU configuration');
  const random=uniform(seed^0x58d5322b);
  const scale=kind==='static'?0:kind==='walk'?1:2;
  const roll0=scale?random()*4-2:0,yaw0=scale?random()*4-2:0;
  const omega=Math.PI*(1.55+.6*random());
  const waves=WAVES.map(([a,i,b,j])=>[scale*a,i*omega,2*Math.PI*random(),
    scale*b,j*omega,2*Math.PI*random()]);

  // Quintic start avoids velocity and acceleration discontinuities at rest.
  // Derivatives below are of the same trajectory used by the optical renderer.
  function state(t,derivatives){
    if(!Number.isFinite(t))throw RangeError('Expected finite time');
    const q=[6+offset,roll0,yaw0,0,0,0,0,0,0,0,0,0];
    if(t<=0)return q;
    if(glance){
      // Smooth yaw excursion, independent of lean. Start in the calibrated
      // direction, turn between .4 and 1.0 s and return between 1.6 and 2.2.
      const u=Math.min(1,Math.max(0,Math.min(t-.4,2.2-t)/.6));
      q[2]+=glance*u*u*(3-2*u);
      if(derivatives)q[8]+=glance*6*u*(1-u)/.6*(t<1.3?1:-1);
    }
    if(!scale)return q;
    const u=Math.min(t/.8,1),v=1-u;
    const h=u**3*(10-15*u+6*u*u),dh=30*u*u*v*v/.8,ddh=60*u*v*(1-2*u)/.64;
    for(let i=0;i<6;i++){
      const w=waves[i],a=w[1]*t+w[2],b=w[4]*t+w[5];
      const x=w[0]*Math.sin(a),y=w[3]*Math.sin(b);
      q[i]+=h*(x+y);
      if(!derivatives)continue;
      const rate=w[1]*w[0]*Math.cos(a)+w[4]*w[3]*Math.cos(b);
      q[i+6]+=i<3 ? h*rate+dh*(x+y)
        : ddh*(x+y)+2*dh*rate-h*(w[1]**2*x+w[4]**2*y);
    }
    return q;
  }
  function at(t){
    const [pitch,roll,yaw,dx,dy,ds]=state(t,false);
    return {pitch,roll,yaw,dx,dy,ds};
  }
  function ideal(t){
    const [p,r,y,,,,dp,dr,dy,ax,ay,az]=state(t,true);
    const cp=Math.cos(p*RAD),sp=Math.sin(p*RAD),cr=Math.cos(r*RAD),sr=Math.sin(r*RAD);
    const cy=Math.cos(y*RAD),sy=Math.sin(y*RAD);
    // Specific force R^T(a - gravity), R=Ry(yaw) Rx(-pitch) Rs(roll).
    const x=(cy*ax-sy*az)/G,s=(sy*ax+cy*az)/G,up=1+ay/G;
    const level=cp*up-sp*s;
    // R^T R' gives body angular velocity, not three independent Euler rates.
    return [cr*x+sr*level,-sr*x+cr*level,sp*up+cp*s,
      RAD*(-dp*cr+dy*cp*sr),RAD*(dp*sr+dy*cp*cr),RAD*(dr+dy*sp)];
  }
  return {at,ideal};
}

function digitize(x,range){
  return Math.max(-32768,Math.min(32767,Math.round(x*32768/range)))*range/32768;
}

function sensor(ideal,seed){
  const random=uniform(seed^0x349c5a19),gauss=normal(random);
  const bias=Array.from({length:6},(_,i)=>(2*random()-1)*(i<3 ? .012 : RAD));
  return k=>{
    const z=ideal(k/HZ);
    for(let i=0;i<6;i++){
      const accel=i<3;
      bias[i]+=(accel ? .00035 : .02*RAD)*Math.sqrt(DT)*gauss();
      const value=z[i]+bias[i]+(accel ? .006 : .18*RAD)*gauss();
      z[i]=digitize(value,accel?2:250*RAD);
    }
    return z;
  };
}

function tilt(x,y,s){
  return [Math.atan2(s,Math.hypot(x,y)),Math.atan2(x,y)];
}

// Invert the local gyro equations with midpoint integration. The intended
// chest poses are far from the Euler singularity at pitch +/-90 degrees.
function integrate(a,wx,wy,ws,dt){
  const [p,r,y]=a;
  let c=Math.cos(r),s=Math.sin(r);
  const yaw=(s*wx+c*wy)/Math.cos(p);
  const pm=p+dt*.5*(-c*wx+s*wy),rm=r+dt*.5*(ws-yaw*Math.sin(p));
  c=Math.cos(rm);s=Math.sin(rm);
  const dy=(s*wx+c*wy)/Math.cos(pm);
  return [p+dt*(-c*wx+s*wy),r+dt*(ws-dy*Math.sin(pm)),y+dt*dy];
}

// The filter sees only timestamped noisy six-axis samples. Exposed separately
// so causality and orientation signs can be tested without the trajectory.
export function estimator(sample){
  const mean=[0,0,0,0,0,0];
  for(let k=-HZ;k<0;k++){
    const m=sample(k);
    for(let i=0;i<6;i++)mean[i]+=m[i]/HZ;
  }
  let attitude=[...tilt(mean[0],mean[1],mean[2]),0];
  let prev=-1,k=-1,wx=0,wy=0,ws=0;
  return t=>{
    if(!Number.isFinite(t)||t<0||t<prev)throw RangeError('IMU read time must be nondecreasing from zero');
    prev=t;
    while((k+1)/HZ+LAG<=t){
      const z=sample(++k),x=z[3]-mean[3],y=z[4]-mean[4],s=z[5]-mean[5];
      attitude=integrate(attitude,(wx+x)/2,(wy+y)/2,(ws+s)/2,DT);
      wx=x;wy=y;ws=s;
      const norm=Math.hypot(z[0],z[1],z[2]);
      const gain=CORRECTION*Math.max(0,1-Math.abs(norm-1)/.2);
      if(gain>0){
        const [p,r]=tilt(z[0],z[1],z[2]);
        attitude[0]+=gain*(p-attitude[0]);
        attitude[1]+=gain*(r-attitude[1]);
      }
    }
    // Predict only from the latest *delivered* rate. Never commit predictions
    // to the filter state; repeated or sparse calls cannot change the answer.
    const [p,r,y]=k<0?attitude:integrate(attitude,wx,wy,ws,t-k/HZ);
    return {pitch:p/RAD,roll:r/RAD,yaw:y/RAD};
  };
}

export function motion(kind,seed,offset=0,glance=0){
  const {at,ideal}=inertialTrack(kind,seed,offset,glance);
  let filter;
  return {at,read(t){
    filter??=estimator(sensor(ideal,seed));
    return filter(t);
  }};
}
export {sensor as sampleIMU};
