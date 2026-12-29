// Experimental resolution sweep. Adapted from ../tof.mjs at 16a7e8ad.
// Do NOT edit the frozen v2 sensor: its byte hashes identify archived runs.
// The 8×8/32 reference is checked end-to-end in array.test.mjs. See ARRAY.md.
const C=299792458, H=6.62607015e-34;
const BIN=.25, BINS=120, SIGMA=.38, PHASES=64, RADIUS=7;
const CM_PER_BIN=C*1e-7*BIN/2; // round-trip nanoseconds -> one-way centimetres
const DETECTION=5, DARK=.1, NEAR=25, FAR=400;
const RAD=Math.PI/180;
const GATE_END=BINS*CM_PER_BIN+30;
const CULL=Math.ceil(GATE_END)+1; // conservative slab incl. rounding margin
const backgroundAt15ms=12;

// Impulse response integrated over each TDC bin. Pre-tabulate fractional delays
// for finite angular samples; do not round an ideal depth to the nearest bin.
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

function ray(camera,i,j){
  const u=(2*i/camera.cols-1)*Math.tan(camera.fov*RAD/2);
  const v=(1-2*j/camera.rows)*Math.tan(camera.vfov*RAD/2);
  const a=camera.pitch*RAD,cs=Math.cos(a),sn=Math.sin(a);
  const cos=1/Math.hypot(1,u,v); // slant -> axial factor
  return {dx:u*cos,dy:(cs*v+sn)*cos,ds:(cs-sn*v)*cos,cos};
}
// Pitch and aperture stay constant across many replay paths. No cached data
// depends on pose, geometry, or observations. Keep the working set bounded.
const lenses=new Map();
function optics(camera,lattice){
  const {cols,rows,fov,vfov,pitch}=camera;
  const side=lattice/cols;
  const key=[cols,lattice,pitch,fov,vfov].join(':');
  if(lenses.has(key))return lenses.get(key);
  let total=0,forward=true;
  const zones=[];
  for(let j=0;j<rows;j++)for(let i=0;i<cols;i++){
    const rays=[];
    for(let b=0;b<side;b++)for(let a=0;a<side;a++){
      const r=ray(camera,i+(a+.5)/side,j+(b+.5)/side);
      r.weight=r.cos**3; // solid angle of one sub-pixel on a rectilinear sensor
      total+=r.weight;rays.push(r);
      if(r.ds<0)forward=false;
    }
    zones.push({center:ray(camera,i+.5,j+.5),rays});
  }
  for(const z of zones)for(const r of z.rays)r.weight/=total;
  const lens={zones,fov,vfov,pitch,forward};
  if(lenses.size===8)lenses.delete(lenses.keys().next().value);
  lenses.set(key,lens);
  return lens;
}

// Only the first opaque surface contributes on a ray, even if too near,
// too dark or outside the detector gate. Distinct rays can contribute at
// distinct times in a single zone. Distances here are radial centimetres.
function illuminate(hist,camera,r,boxes,budget){
  const {dx,dy,ds}=r;
  let range=GATE_END,albedoCos=0;
  for(const b of boxes){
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
    // All supported horizontal lattices are even: no zero X direction.
    const a=(b.x0-camera.x)/dx,h=(b.x1-camera.x)/dx;
    if(Math.min(a,h)>enter){enter=Math.min(a,h);normal=Math.abs(dx)}
    if(enter>Math.min(exit,Math.max(a,h))||enter>=range)continue;
    range=enter;albedoCos=b.rho*normal;
  }
  if(hist===null)return range; // noiseless centre ray: no material or detector model
  if(!albedoCos||range<5)return false; // transmit blanking / inside an occluder
  const mu=budget*r.weight*r.cos*albedoCos/((range*.01)**2);
  const delay=range/CM_PER_BIN,base=Math.floor(delay);
  const pulse=kernels[Math.floor((delay-base)*PHASES)];
  for(let j=0;j<pulse.length;j++){
    const i=base+j-RADIUS;
    if(i>=0&&i<BINS)hist[i]+=mu*pulse[j];
  }
  return true;
}

// Estimator only accesses binned counts and a calibrated background estimate.
// Maximise a smoothed histogram, then take the local background-subtracted
// centroid. A mixed zone reports the dominant lobe, not the nearest surface.
function estimate(hist,ambient){
  let peak=0,best=-Infinity;
  for(let i=0;i<BINS;i++){
    const v=hist[i]*3+2*((i?hist[i-1]:0)+(i<BINS-1?hist[i+1]:0))+
      (i>=2?hist[i-2]:0)+(i<BINS-2?hist[i+2]:0);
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
  return {hist,binNs:BIN,peak,range:ok?range:0,snr,signal,ambient,status,
    confidence:ok?snr/(snr+DETECTION):0};
}

// Empty zones depend only on the detector background and a zone stream.
// Repeated path comparisons often reuse those streams. Cache at most 24,576
// zones (~11 MiB of histograms), never retaining poses or scene hits.
// Copies on both sides ensure mutating a returned frame cannot taint a replay.
const darkFrames=new Map();
let cachedZones=0;
function darkFrame(bg,opportunities,seed,camera,n){
  const key=[bg,opportunities,seed,camera,n].join(':');
  if(darkFrames.has(key))return darkFrames.get(key);
  while(cachedZones+n>24576){
    const first=darkFrames.keys().next().value;
    cachedZones-=darkFrames.get(first).length/BINS;
    darkFrames.delete(first);
  }
  const slots=new Float32Array(n*BINS).fill(-1); // negative counts denote unfilled zones
  cachedZones+=n;
  darkFrames.set(key,slots);
  return slots;
}

export function createArray(cfg,objects,rigFunction,mode='fixed',lattice=32){
  const {res,exposure=15,ambient=backgroundAt15ms,power=100}=cfg;
  if(![4,8,16].includes(res))throw RangeError('res must be 4, 8 or 16');
  if(![32,64].includes(lattice))throw RangeError('lattice must be 32 or 64');
  if(!['fixed','equal','ideal'].includes(mode))throw RangeError('unknown array mode');
  const ideal=mode==='ideal',n=res*res,area=64/n;
  // In fixed mode all sub-rays share one unchanged optical budget. Detector
  // area (background, dark current and independent channels) scales per zone.
  // Equal mode buys the same nominal resources per zone as the 8×8 reference.
  const detector=mode==='equal'?1:area;
  const bg=(ambient+DARK)*exposure/15*detector;
  const photons=.002*(power/100)*(exposure*.001)*940e-9/(H*C);
  const budget=photons*.024*(.0008**2)/4*(mode==='equal'?1/area:1);
  const opportunities=4*Math.round(4e3*exposure)*detector; // 4 MHz per first-hit channel
  const boxes=objects.map(({x,y,s,w,h,d,rho=.5})=>({
    x0:x-w/2,x1:x+w/2,y0:y-h/2,y1:y+h/2,s0:s-d/2,s1:s+d/2,rho
  }));
  const pBg=-Math.expm1(-bg/opportunities);
  let lens,blank;
  return function sense(pose,index,exposurePoses=[pose]){
    const cameras=rigFunction(cfg,pose),points=[];
    const samples=ideal?null:exposurePoses.map(p=>rigFunction(cfg,p));
    const views=cameras.map((camera,k)=>{
      // Keep both axes at 45°, including when used directly with ../sense.mjs
      // whose non-8 camera defaults to a rectangular image.
      if(camera.cols!==res||camera.rows!==res||camera.fov!==45||camera.vfov!==45)
        camera={...camera,cols:res,rows:res,fov:45,vfov:45};
      const {cols,rows,pitch,fov,vfov}=camera;
      if(!lens||lens.pitch!==pitch||lens.fov!==fov||lens.vfov!==vfov)
        lens=optics(camera,ideal?0:lattice);
      const depth=new Float32Array(cols*rows);
      if(ideal){
        for(let z=0;z<n;z++){
          const r=lens.zones[z].center,d=illuminate(null,camera,r,boxes,0);
          if(d<NEAR||d>FAR)continue;
          depth[z]=d*r.cos;
          points.push([camera.x+d*r.dx,camera.y+d*r.dy,camera.s+d*r.ds]);
        }
        return {...camera,depth};
      }
      let origins=samples.map(v=>v[k]);
      if(!origins.length)origins=[camera];
      if(origins.every(o=>o.x===origins[0].x&&o.y===origins[0].y&&o.s===origins[0].s))
        origins.length=1;
      // Slab culling includes near blind occluders, and never reorders ties.
      const active=origins.map(o=>boxes.filter(b=>b.s0<=o.s+CULL &&
        b.s1>=(lens.forward?o.s:o.s-CULL)));
      const frameSeed=cfg.seed^Math.imul(index+1,0x7feb352d);
      const dark=cfg.noise?darkFrame(bg,opportunities,frameSeed,k,n):null;
      const zones=lens.zones.map(({center,rays},z)=>{
        const hist=new Float32Array(BINS);
        let received=false;
        for(let j=0;j<origins.length;j++){
          if(!active[j].length)continue;
          for(const r of rays)
            if(illuminate(hist,origins[j],r,active[j],budget/origins.length))received=true;
        }
        if(!received&&!dark&&blank){
          hist.set(blank.hist);
          return {...blank,hist};
        }
        const offset=z*BINS;
        if(!received&&dark&&dark[offset]>=0){
          hist.set(dark.subarray(offset,offset+BINS));
        }else{
          const seed=frameSeed^Math.imul(k*n+z+1,0x846ca68b);
          detect(hist,bg,pBg,opportunities,cfg.noise,seed);
          if(!received&&dark)dark.set(hist,offset);
        }
        const zone=estimate(hist,bg);
        if(!received&&!dark)blank={...zone,hist:hist.slice()};
        if(zone.range){
          const d=zone.range;
          depth[z]=d*center.cos;
          points.push([camera.x+d*center.dx,camera.y+d*center.dy,camera.s+d*center.ds]);
        }
        return zone;
      });
      return {...camera,depth,zones};
    });
    return {t:pose.t,views,points};
  };
}
