// A second, fixed compact-histogram envelope. The resolution, addressing
// and bandwidth are explicit; this is not an emulation of CH bin scaling.
import {createOptical} from '../sweep/optical.mjs';
import {weakReader,band,compactSize} from './weak.mjs';

export const tiles=Object.freeze({left:1,top:1,cols:6,rows:4,start:6,bins:48});
const {left,top,cols,rows,start,bins}=tiles;
export const cell=Array.from({length:cols*rows},(_,j)=>8*(top+Math.floor(j/cols))+left+j%cols);
export function crop(bins64){
  if(bins64.length!==64*120)throw Error('Expected 64 by 120 array');
  const a=new Uint16Array(cell.length*bins);
  for(let j=0;j<cell.length;j++){
    const i=cell[j]*120+start;
    for(let k=0;k<bins;k++)a[j*bins+k]=Math.min(65535,bins64[i+k]);
  }
  return a;
}
export function extraChannel(cfg,objects){
  const read=weakReader(cfg);
  let bins,bg;
  const sensor=createOptical(cfg,objects,(v,b)=>{bins=v;bg=b});
  return (camera,index,samples)=>{
    const raw=sensor(camera,index,samples);
    raw.weak=read(raw.t,raw.depth,bins,bg);
    // Two mutually exclusive acquisition regions stored side by side ONLY
    // for offline controls. Online paths may use one or the other.
    raw.band=band(bins,new Uint16Array(compactSize));
    raw.tile=crop(bins);
    raw.ambient=bg;
    return raw;
  };
}
