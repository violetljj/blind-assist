// Single moving 8×8 dToF. Derived from ../tof.mjs (8cbaaa92); keep v2 immutable.
// Local optics and independent world-space exposure samples: see OPTICAL.md.
import {intersect} from './capsule.mjs';
const C=299792458, H=6.62607015e-34;
const BIN=.25, BINS=120, SIGMA=.38, PHASES=64, RADIUS=7;
const CM_PER_BIN=C*1e-7*BIN/2; // round-trip nanoseconds -> one-way centimetres
const DETECTION=5, DARK=.1, NEAR=25, FAR=400;
const RAD=Math.PI/180;
const GATE_END=BINS*CM_PER_BIN+30;
const CULL=Math.ceil(GATE_END)+1; // conservative slab incl. rounding margin
const backgroundAt15ms=12;

// Impulse response integrated over each TDC bin. Pre-tabulate fractional delays
// for the sub-rays per zone; do not round an ideal depth to the nearest bin.
const kernels=Array.from({length:PHASES},(_,phase)=>{
  const pulse=new Float64Array(2*RADIUS+1);
  let total=0;
  for(let j=0;j<pulse.length;j++){
    for(let k=0;k<8;k++){
      const dt=(j-RADIUS+(k+.5)/8-(phase+.5)/PHASES)*BIN/SIGMA;
      pulse[j]+=Math.exp(-.5*dt*dt);
    }
    total+=pulse[j];
  }
  return pulse.map(w=>w/total);
});

// Each zone has a separate stream. Moving a reflector must not perturb noise in
// unrelated zones. This avoids an expensive full pulse-by-pulse Monte Carlo.
function uniform(x){
  x=Math.imul(x^(x>>>15),x|1);
  x^=x+Math.imul(x^(x>>>7),x|61);
  return (((x^(x>>>14))>>>0)+.5)/4294967296;
}
function detect(hist,bg,pBg,opportunities,noise,seed){
  // Independent Poisson arrivals; a channel is disabled for the rest of
  // this pulse after its first event. Keep the zone's RNG state local.
  const inc=0x6d2b79f5;
  let available=opportunities;
  for(let i=0;i<BINS;i++){
    const p=hist[i]===0?pBg:-Math.expm1(-(hist[i]+bg)/opportunities);
    const mean=available*p;
    let n=mean;
    if(noise){
      if(mean<24&&p<.01){
        const lim=Math.exp(-mean);
        let count=0,w=uniform(seed=(seed+inc)|0);
        while(w>lim){w*=uniform(seed=(seed+inc)|0);count++}
        n=Math.min(available,count);
      }else{
        const a=uniform(seed=(seed+inc)|0),b=uniform(seed=(seed+inc)|0);
        const z=Math.sqrt(-2*Math.log(a))*Math.cos(2*Math.PI*b);
        n=Math.min(available,Math.max(0,Math.round(mean+z*Math.sqrt(mean*(1-p)))));
      }
    }
    available-=n;
    hist[i]=n;
  }
}

// Local vector [u,v,1] -> roll in the sensor plane, then pitch, then yaw.
// Columns (right, up, forward) map sensor coordinates into world [x,y,s].
export function basis({roll=0,pitch=0,yaw=0}){
  const r=roll*RAD,p=pitch*RAD,a=yaw*RAD;
  if(!Number.isFinite(r+p+a))throw RangeError('invalid optical orientation');
  const cr=Math.cos(r),sr=Math.sin(r),cp=Math.cos(p),sp=Math.sin(p),
    cy=Math.cos(a),sy=Math.sin(a);
  return [
    [cy*cr-sy*sp*sr,cp*sr,-sy*cr-cy*sp*sr],
    [-cy*sr-sy*sp*cr,cp*cr,sy*sr-cy*sp*cr],
    [sy*cp,sp,cy*cp]
  ];
}

const ZONES=64,TAN=Math.tan(45*RAD/2);
const allZones=Uint8Array.from({length:ZONES},(_,z)=>z);
const cu=new Float64Array(ZONES),cv=new Float64Array(ZONES),axial=new Float64Array(ZONES);
for(let z=0;z<ZONES;z++){
  cu[z]=((z%8+.5)/4-1)*TAN;cv[z]=(1-((z>>3)+.5)/4)*TAN;
  axial[z]=1/Math.hypot(1,cu[z],cv[z]);
}

// Finite integration grids, built on demand. Normalise once over the
// entire FoV (not per active slot), retaining the original traversal order.
const grids=new Map();
function lattice(sub){
  if(![4,8,12,16,24,32,48].includes(sub))throw RangeError('invalid sub-grid');
  if(grids.has(sub))return grids.get(sub);
  const rays=sub*sub,n=ZONES*rays;
  const u=new Float64Array(n),v=new Float64Array(n);
  const cos=new Float64Array(n),weight=new Float64Array(n);
  let total=0,i=0;
  for(let z=0;z<ZONES;z++){
    const col=z%8,row=z>>3;
    for(let b=0;b<sub;b++)for(let a=0;a<sub;a++,i++){
      u[i]=((col+(a+.5)/sub)/4-1)*TAN;
      v[i]=(1-(row+(b+.5)/sub)/4)*TAN;
      cos[i]=1/Math.hypot(1,u[i],v[i]);
      weight[i]=cos[i]**3;total+=weight[i];
    }
  }
  for(let i=0;i<weight.length;i++)weight[i]/=total;
  const grid={rays,u,v,cos,weight};
  grids.set(sub,grid);
  return grid;
}

function schedule(slots){
  if(slots===undefined)return null;
  if(!(Array.isArray(slots)||ArrayBuffer.isView(slots))||slots.length!==ZONES)
    throw RangeError('slots must assign all 64 zones');
  const order=[[],[],[],[]];
  for(let z=0;z<ZONES;z++){
    const k=slots[z];
    if(!Number.isInteger(k)||k<0||k>3)throw RangeError('slot index must be 0..3');
    order[k].push(z);
  }
  return order;
}

// Conservative acceleration only: bound the box in camera axes, then its
// slopes. For a box touching the camera plane fall back to all angular bins.
// Keep insertion order (ties), including occluders inside the near blind area.
function groupBoxes(groups,boxes,c,R,U,F){
  for(const group of groups)group.n=0;
  for(const b of boxes){
    const x=b.x-c.x,y=b.y-c.y,s=b.s-c.s;
    const f=F[0]*x+F[1]*y+F[2]*s;
    const df=Math.abs(F[0])*b.hw+Math.abs(F[1])*b.hh+Math.abs(F[2])*b.hd;
    const near=f-df,far=f+df;
    if(far<0||near>CULL)continue;
    let left=0,right=7,top=0,bottom=7;
    if(near>1e-8){
      const r=R[0]*x+R[1]*y+R[2]*s,a=U[0]*x+U[1]*y+U[2]*s;
      const dr=Math.abs(R[0])*b.hw+Math.abs(R[1])*b.hh+Math.abs(R[2])*b.hd;
      const da=Math.abs(U[0])*b.hw+Math.abs(U[1])*b.hh+Math.abs(U[2])*b.hd;
      const k=4/TAN;
      left=Math.max(0,Math.floor(4+k*(r-dr)/(r-dr<0?near:far)));
      right=Math.min(7,Math.floor(4+k*(r+dr)/(r+dr>0?near:far)));
      top=Math.max(0,Math.floor(4-k*(a+da)/(a+da>0?near:far)));
      bottom=Math.min(7,Math.floor(4-k*(a-da)/(a-da<0?near:far)));
    }
    for(let j=top;j<=bottom;j++)for(let i=left;i<=right;i++){
      const group=groups[j*8+i];
      group.boxes[group.n++]=b;
    }
  }
}

// Only the first opaque surface contributes on a ray, even if too near,
// too dark or outside the detector gate. Distinct rays can contribute at
// distinct times in a single zone. Distances here are radial centimetres.
function illuminate(hist,camera,dx,dy,ds,group,budget,weight,cos){
  let range=GATE_END,albedoCos=0;
  for(let k=0;k<group.n;k++){
    const b=group.boxes[k];
    if(b.segment){
      const hit=intersect(camera,dx,dy,ds,b.segment);
      if(hit&&hit.t<range){range=hit.t;albedoCos=b.rho*hit.mu}
      continue;
    }
    let enter=0,exit=range,normal=0;
    if(Math.abs(ds)<1e-12){if(camera.s<b.s0||camera.s>b.s1)continue}
    else{
      const a=(b.s0-camera.s)/ds,h=(b.s1-camera.s)/ds;
      enter=Math.max(enter,Math.min(a,h));exit=Math.min(exit,Math.max(a,h));
      normal=Math.abs(ds);
      if(enter>exit)continue;
    }
    if(Math.abs(dy)<1e-12){if(camera.y<b.y0||camera.y>b.y1)continue}
    else{
      const a=(b.y0-camera.y)/dy,h=(b.y1-camera.y)/dy;
      if(Math.min(a,h)>enter){enter=Math.min(a,h);normal=Math.abs(dy)}
      exit=Math.min(exit,Math.max(a,h));
      if(enter>exit)continue;
    }
    // Unlike the pitch-only rig, roll or yaw may make dx exactly zero.
    if(Math.abs(dx)<1e-12){if(camera.x<b.x0||camera.x>b.x1)continue}
    else{
      const a=(b.x0-camera.x)/dx,h=(b.x1-camera.x)/dx;
      if(Math.min(a,h)>enter){enter=Math.min(a,h);normal=Math.abs(dx)}
      if(enter>Math.min(exit,Math.max(a,h)))continue;
    }
    if(enter>=range)continue;
    range=enter;albedoCos=b.rho*normal;
  }
  if(!albedoCos||range<5)return false; // transmit blanking / inside an occluder
  const mu=budget*weight*cos*albedoCos/((range*.01)**2);
  const delay=range/CM_PER_BIN,base=Math.floor(delay);
  const pulse=kernels[Math.floor((delay-base)*PHASES)];
  for(let j=0;j<pulse.length;j++){
    const i=base+j-RADIUS;
    if(i>=0&&i<BINS)hist[i]+=mu*pulse[j];
  }
  return true;
}

// Find the strongest distinct lobe on either side of the dominant one. The
// valley, separation and non-overlapping centroid windows reject pulse wings.
function secondPeak(hist,bg,peak,z,{profile,secondary,secondarySignal}){
  let best=0;
  for(let step=-1;step<=1;step+=2){
    let valley=Infinity;
    for(let i=peak+step;i>0&&i<BINS-1;i+=step){
      const top=profile[i]-9*bg;
      valley=Math.min(valley,top);
      if(Math.abs(i-peak)<8||top<=best||valley>.60*top||
        profile[i]<=profile[i-1]||profile[i]<profile[i+1])continue;
      const l=Math.max(i-4,step>0?peak+5:0);
      const h=Math.min(i+4,step<0?peak-5:BINS-1);
      let total=0,mass=0,moment=0;
      for(let j=l;j<=h;j++){
        const w=Math.max(0,hist[j]-bg);
        total+=hist[j];mass+=w;moment+=w*(j+.5);
      }
      const signal=total-bg*(h-l+1);
      if(signal/Math.sqrt(Math.max(1,total))<5.5)continue;
      const d=moment/mass*CM_PER_BIN;
      if(d<NEAR||d>FAR)continue;
      best=top;
      secondary[z]=d*axial[z];
      secondarySignal[z]=signal;
    }
  }
}

// Estimator only accesses binned counts and a calibrated background estimate.
// Maximise a smoothed histogram, then take the local background-subtracted
// centroid. Primary output remains the dominant lobe, not the nearest surface.
function estimate(hist,ambient,diagnostic,signals,z,dual){
  let peak=0,best=-Infinity;
  for(let i=0;i<BINS;i++){
    const v=hist[i]*3+2*((i?hist[i-1]:0)+(i<BINS-1?hist[i+1]:0))+
      (i>=2?hist[i-2]:0)+(i<BINS-2?hist[i+2]:0);
    if(dual)dual.profile[i]=v;
    if(v>best){best=v;peak=i}
  }
  let mass=0,moment=0,total=0;
  const l=Math.max(0,peak-4),h=Math.min(BINS-1,peak+4);
  for(let i=l;i<=h;i++){
    const w=Math.max(0,hist[i]-ambient);
    total+=hist[i];mass+=w;moment+=w*(i+.5);
  }
  const signal=Math.max(0,total-ambient*(h-l+1));
  const snr=signal/Math.sqrt(Math.max(1,total));
  const range=mass>0?moment/mass*CM_PER_BIN:0;
  const status=snr<DETECTION?'weak':range<NEAR||range>FAR?'outside':'ok';
  const ok=status==='ok';
  if(dual&&snr>=DETECTION)secondPeak(hist,ambient,peak,z,dual);
  if(ok&&signals)signals[z]=signal;
  if(!diagnostic)return ok?range:0;
  return {hist:hist.slice(),binNs:BIN,peak,range:ok?range:0,snr,signal,ambient,status,
    confidence:ok?snr/(snr+DETECTION):0};
}

// Cache only measured depth and net count of dark-only zones, never a scene,
// pose or histogram. 384 slots (dual costs two) = 192 KiB plus map overhead.
const darkFrames=new Map();
let slotsUsed=0;
function extraReturns(){
  return {secondary:new Float32Array(ZONES),secondarySignal:new Float32Array(ZONES)};
}
function darkDepth(bg,opportunities,seed,dual){
  const key=[bg,opportunities,seed,dual].join(':');
  if(darkFrames.has(key))return darkFrames.get(key);
  const slots={depth:new Float32Array(ZONES).fill(-1),signal:new Float32Array(ZONES)};
  if(dual)Object.assign(slots,extraReturns());
  slotsUsed+=dual?2:1;
  while(slotsUsed>384){
    const first=darkFrames.keys().next().value;
    slotsUsed-=darkFrames.get(first).secondary?2:1;
    darkFrames.delete(first);
  }
  darkFrames.set(key,slots);
  return slots;
}

function same(a,b){
  return a.x===b.x&&a.y===b.y&&a.s===b.s&&
    a.pitch===b.pitch&&a.roll===b.roll&&a.yaw===b.yaw;
}
function checkOrigin({x,y,s}){
  if(!Number.isFinite(x)||!Number.isFinite(y)||!Number.isFinite(s))
    throw RangeError('invalid optical origin');
}

export function createOptical(cfg,objects,observe=null){
  if(observe!==null&&typeof observe!=='function')throw TypeError('Invalid histogram observer');
  const {res=8,fov=45,exposure=15,ambient=backgroundAt15ms,power=100,
    noise=false,keepZones=false,seed=0,sub=4}=cfg;
  const quality=cfg.quality===true;
  const profile=cfg.dual===true?new Float64Array(BINS):null;
  if(res!==8||fov!==45)throw RangeError('only 8×8, 45° is supported');
  const {rays,u,v,cos,weight}=lattice(sub);
  const slots=schedule(cfg.slots);
  const bg=(ambient+DARK)*exposure/15;
  const photons=.002*(power/100)*(exposure*.001)*940e-9/(H*C);
  const budget=photons*.024*(.0008**2)/4;
  const opportunities=4*Math.round(4e3*exposure);
  if(!(opportunities>0&&bg>=0&&budget>=0&&Number.isFinite(opportunities+bg+budget)))
    throw RangeError('invalid optical budget');
  const pBg=-Math.expm1(-bg/opportunities);
  const boxes=objects.map(({x,y,s,w,h,d,rho=.5,segment})=>({
    segment,
    x,y,s,hw:w/2+1e-7,hh:h/2+1e-7,hd:d/2+1e-7, // pad only the broad phase
    x0:x-w/2,x1:x+w/2,y0:y-h/2,y1:y+h/2,s0:s-d/2,s1:s+d/2,rho
  }));
  const counts=new Float32Array(ZONES*BINS),lit=new Uint8Array(ZONES);
  const groups=Array.from({length:ZONES},(_,z)=>({
    n:0,boxes:[],hist:counts.subarray(z*BINS,(z+1)*BINS)
  }));
  function integrate(c,energy,active){
    checkOrigin(c);
    const [R,U,F]=basis(c);
    groupBoxes(groups,boxes,c,R,U,F);
    for(let k=0;k<active.length;k++){
      const z=active[k],group=groups[z];
      if(!group.n)continue;
      for(let i=z*rays;i<(z+1)*rays;i++){
        const dx=(R[0]*u[i]+U[0]*v[i]+F[0])*cos[i];
        const dy=(R[1]*u[i]+U[1]*v[i]+F[1])*cos[i];
        const ds=(R[2]*u[i]+U[2]*v[i]+F[2])*cos[i];
        if(illuminate(group.hist,c,dx,dy,ds,group,energy,weight[i],cos[i]))lit[z]=1;
      }
    }
  }
  return function sense(camera,index,exposureCameras=[camera]){
    if(slots&&exposureCameras.length!==4&&exposureCameras.length!==12)
      throw RangeError('four slots require 4 or 12 cameras, in slot order');
    const samples=exposureCameras.length?exposureCameras:[camera];
    counts.fill(0);lit.fill(0);
    if(samples.every(c=>same(c,samples[0])))integrate(samples[0],budget,allZones);
    else if(!slots){
      for(const c of samples)integrate(c,budget/samples.length,allZones);
    }else{
      // Exposure, background and first-hit budget are per slot. Each zone
      // belongs to exactly one slot and sees only that slot's poses.
      const per=samples.length/4;
      for(let k=0;k<4;k++){
        const first=k*per,c=samples[first];
        const n=per===1||same(c,samples[first+1])&&same(c,samples[first+2])?1:per;
        for(let j=0;j<n;j++)integrate(samples[first+j],budget/n,slots[k]);
      }
    }
    const frameSeed=seed^Math.imul(index+1,0x7feb352d);
    const dual=profile?{profile,...extraReturns()}:null;
    const dark=keepZones||observe?null:darkDepth(bg,opportunities,noise?frameSeed:'mean',!!dual);
    const depth=new Float32Array(ZONES);
    const signal=quality?new Float32Array(ZONES):null;
    const zones=keepZones?[]:null;
    for(let z=0;z<ZONES;z++){
      const empty=!lit[z]&&dark;
      if(empty&&dark.depth[z]>=0){
        depth[z]=dark.depth[z];
        if(signal)signal[z]=dark.signal[z];
        if(dual){
          dual.secondary[z]=dark.secondary[z];
          dual.secondarySignal[z]=dark.secondarySignal[z];
        }
        continue;
      }
      const hist=groups[z].hist;
      detect(hist,bg,pBg,opportunities,noise,frameSeed^Math.imul(z+1,0x846ca68b));
      const value=estimate(hist,bg,keepZones,empty?dark.signal:signal,z,dual);
      if(keepZones)zones.push(value);
      depth[z]=(keepZones?value.range:value)*axial[z];
      if(empty){
        dark.depth[z]=depth[z];
        if(signal)signal[z]=dark.signal[z];
        if(dual){
          dark.secondary[z]=dual.secondary[z];
          dark.secondarySignal[z]=dual.secondarySignal[z];
        }
      }
    }
    const raw={t:camera.t,depth};
    if(signal)raw.signal=signal;
    if(dual){
      raw.secondary=dual.secondary;
      raw.secondarySignal=dual.secondarySignal;
    }
    if(zones)raw.zones=zones;
    // Optional post-detector research tap. Every channel, including pure
    // background, has been sampled. The scratch buffer expires at return.
    if(observe)observe(counts,bg);
    return raw;
  };
}

// Do not inspect scene geometry, true poses, photon counts or confidence.
// Multiple independent estimates may be projected from the same observation.
export function project({t,depth:measurement},assumedCamera){
  checkOrigin(assumedCamera);
  if(measurement?.length!==ZONES)throw RangeError('expected 64 axial depths');
  const {x,y,s,pitch=0,roll=0,yaw=0}=assumedCamera;
  const [R,U,F]=basis(assumedCamera);
  const depth=new Float32Array(measurement),points=[];
  for(let z=0;z<ZONES;z++){
    const d=depth[z];
    if(!d)continue;
    points.push([
      x+d*(R[0]*cu[z]+U[0]*cv[z]+F[0]),
      y+d*(R[1]*cu[z]+U[1]*cv[z]+F[1]),
      s+d*(R[2]*cu[z]+U[2]*cv[z]+F[2])
    ]);
  }
  const view={x,y,s,cols:8,rows:8,pitch,roll,yaw,fov:45,vfov:45,depth};
  return {t,views:[view],points};
}
