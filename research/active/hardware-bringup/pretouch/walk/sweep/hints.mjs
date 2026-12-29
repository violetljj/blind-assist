// Body-displacement diagnostics only. The simulated side information is
// deliberately NOT available to a single ToF and its co-mounted six-axis IMU.
// Span is the control that uses no side information at all.
export const adapters=['span3','span6','side','biased','rounded','exact'];

export function offsetPose(p,cm,forehead){
  // Coordinates are local to the mounting site, with nominal torso base 0.
  return Object.freeze({...p,x:forehead?-cm:0,lean:cm});
}

export function expand(make,radius){
  if(![3,6].includes(radius))throw Error('Invalid support span');
  return cfg=>{
    const centre=make(cfg),left=make(cfg),right=make(cfg),head=cfg.mount==='forehead';
    return (p,f)=>{
      const a=centre(p,f),b=left(offsetPose(p,-radius,head),f),c=right(offsetPose(p,radius,head),f);
      // Never suppress or reassign an active centre warning.
      const level=v=>Math.max(v.left,v.right);
      if(level(a)>=.45)return a;
      const extra=level(b)>=level(c)?b:c;
      return level(extra)>=.45?extra:a;
    };
  };
}

export function makeHint(obs,poses,kind){
  if(!['side','biased','rounded','exact'].includes(kind)||!obs.origins||obs.ticks.length!==poses.length)
    throw Error('Unsupported external displacement input');
  const k=Math.imul(obs.unit.wearSeed^0x13579bd,0x61c88647);
  const error=4*((k^(k>>>15))>>>0)/4294967296-2;
  const head=obs.calibration.mount==='forehead';
  const ticks=obs.ticks.map(({p,f},i)=>{
    if(Math.abs(p.t-i/60)>1e-8||poses[i].t!==p.t)throw Error('Unexpected displacement clock');
    // Hypothetical external sample every 6 clocks. Available 6 clocks later.
    // Before its first delivery, no side input at all. Exact is an oracle.
    const source=6*(Math.floor(i/6)-1);
    let cm=0;
    if(kind==='exact')cm=poses[i].lean;
    else if(source>=0){
      const observed=poses[source].lean+(kind==='side'?0:error);
      cm=kind==='rounded'?Math.round(observed):Math.abs(observed)<3?0:6*Math.sign(observed);
    }
    return {p:offsetPose(p,Math.max(-13,Math.min(13,cm)),head),f};
  });
  return {...obs,ticks};
}
