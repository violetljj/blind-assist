// Information-model sensitivity, not a driver, device calibration or photon
// reconstruction. Input is the existing simulated 24 × 48 counted tile only.
import {tiles} from './crop.mjs';

const zones=tiles.cols*tiles.rows;
const allowed=n=>n===zones*tiles.bins||n===zones*46;
export const uncertainty=Object.freeze({
  mild:Object.freeze({gain:.10,background:.08,step:1/32}),
  harsh:Object.freeze({gain:.40,background:.32,step:1/4})
});

// Deterministic independent-index perturbations in [-1,1). Never consume
// different numbers of random draws because a target is present or absent.
function jitter(i){
  i=Math.imul(i^(i>>>16),0x7feb352d);
  i=Math.imul(i^(i>>>15),0x846ca68b);
  return ((i^(i>>>16))>>>0)/2147483648-1;
}
function verify(t,depth){
  if(!Number.isFinite(t)||t<0||depth?.length!==64)throw Error('Invalid compact stream');
}

// The host receives signed background-subtracted bins plus a separate ambient
// value per zone. A single calibrated scale is assumed. Re-centre around a
// common median for stripe(), which accepts only one background value.
export function toStripe({net,levels,depth,t},countsPerUnit=1){
  verify(t,depth);
  if(!allowed(net?.length)||levels?.length!==zones||
    !(countsPerUnit>0&&Number.isFinite(countsPerUnit)))throw Error('Invalid compact data');
  const sorted=Float64Array.from(levels).sort();
  if(!(sorted[0]>=0&&Number.isFinite(sorted[zones-1])))throw Error('Invalid ambient level');
  const ambient=countsPerUnit*(sorted[zones/2-1]+sorted[zones/2])/2;
  const tile=new Float32Array(net.length);
  for(let i=0;i<net.length;i++){
    if(!Number.isFinite(net[i]))throw Error('Invalid CNH bin');
    tile[i]=Math.max(0,countsPerUnit*net[i]+ambient);
  }
  return {tile,ambient,depth,t};
}

// No new photon draws. Gain error persists across frames, background residual
// has both persistent and varying components. Rounding is a host-side stress
// applied in arbitrary calibrated units, not the CNH mantissa precision.
export function stress({tile,ambient,depth,t},{kind,seed}){
  verify(t,depth);
  if(!allowed(tile?.length)||!(ambient>=0&&Number.isFinite(ambient))||
    !Number.isSafeInteger(seed)||!Object.hasOwn(uncertainty,kind))
    throw Error('Invalid pressure configuration');
  const {gain,background,step}=uncertainty[kind];
  const global=jitter(seed^0x3441ce3d),time=Math.imul(Math.round(t*1e6),0x25d62e33);
  const net=new Float64Array(tile.length),levels=new Float64Array(zones),width=tile.length/zones;
  const bound=background*Math.sqrt(ambient);
  for(let z=0;z<zones;z++){
    const key=seed^Math.imul(z+1,0x9e3779b9);
    const scale=1+gain*(.7*global+.3*jitter(key));
    const shift=.5*(jitter(key^0xb973bded)+jitter(key^0x1b873593^time));
    const bg=Math.max(0,ambient+bound*shift);
    levels[z]=step*Math.round(bg*scale/step);
    for(let j=z*width;j<(z+1)*width;j++){
      if(!(tile[j]>=0&&Number.isFinite(tile[j])))throw Error('Invalid counted bin');
      net[j]=step*Math.round((tile[j]-bg)*scale/step);
    }
  }
  return toStripe({net,levels,depth,t});
}
