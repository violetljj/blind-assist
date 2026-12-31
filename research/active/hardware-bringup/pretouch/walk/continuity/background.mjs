// Recover a scalar background estimate in the *simulated* count domain.
// Use the bulk of the packet, not the maximum or a labelled empty zone.
// No assumption that reported background exactly matches this exposure.
export function centre(counts,reported){
  if(counts?.length!==576||!Number.isFinite(reported)||reported<0)
    throw Error('Bad background packet');
  for(const x of counts)if(!(x>=0&&Number.isFinite(x)))throw Error('Invalid count');
  if(reported<1)return reported;
  const scale=Math.sqrt(reported+.4);
  let mid=reported;
  for(let i=0;i<3;i++){
    let sum=0,mass=0;
    for(let j=0;j<counts.length;j++){
      const x=counts[j],d=(x-mid)/(3*scale);
      if(Math.abs(d)>=1)continue;
      const w=(1-d*d)**2;
      sum+=w*x;mass+=w;
    }
    if(mass<counts.length/3)return reported;
    mid=sum/mass;
  }
  // Small upward allowance for pile-up, discretization and the asymmetric
  // count distribution. Chosen on historical packets only.
  return mid+.04*scale;
}

export function balance(packet,mode='robust'){
  const {counts,ambient}=packet;
  if(mode==='nominal')return packet;
  const bulk=centre(counts,ambient),scale=Math.sqrt(ambient+.4);
  const delta=Math.min(.75*scale,Math.max(-.75*scale,bulk-ambient));
  let value;
  if(mode==='floor')value=ambient+Math.max(0,delta);
  else if(mode==='robust')value=ambient+delta;
  else if(mode==='guard')value=ambient+(Math.abs(delta)>.11*scale?delta:0);
  else throw Error('Unknown estimator');
  return {counts,ambient:value};
}
