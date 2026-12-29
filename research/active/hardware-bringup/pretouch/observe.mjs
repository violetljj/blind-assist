// Virtual depth camera. Render only the test obstacle, NOT the visual set or the dummy.
import {SENSORS, LENS_Z, lensY, railZ, headAt, block} from './model.mjs';

function random(seed) {
  let s=seed>>>0;
  return ()=>{s=(Math.imul(1664525,s)+1013904223)>>>0;return s/4294967296};
}

export function makeCamera(c) {
  const {cols,rows,drop,noise,poseError}=SENSORS[c.sensor];
  const dir=c.pitch*Math.PI/180,cs=Math.cos(dir),sn=Math.sin(dir);
  const tanX=Math.tan(43.5*Math.PI/180),tanY=Math.tan(29*Math.PI/180);
  const xSlope=Array.from({length:cols},(_,i)=>((i+.5)*2/cols-1)*tanX);
  const {lo,hi}=block(c),y0=lensY(c.height);
  // For each ray, the X/Y slab intersection is constant throughout this run.
  const rays=[];
  for(let j=0;j<rows;j++){
    const up=(1-(j+.5)*2/rows)*tanY;
    const dy=cs*up+sn,dz=cs-sn*up;
    for(let i=0;i<cols;i++){
      const dx=xSlope[i];
      let near=0,far=Infinity;
      for (let k=0;k<2;k++) {
        const u=k?dy:dx,v=k?y0:0;
        if(Math.abs(u)<1e-10){
          if(v<lo[k] || v>hi[k])far=-1;
        }else{
          const a=(lo[k]-v)/u,b=(hi[k]-v)/u;
          near=Math.max(near,Math.min(a,b));far=Math.min(far,Math.max(a,b));
        }
      }
      if(near<=far)rays.push({pixel:j*cols+i,dx,dy,dz,near,far});
    }
  }
  return (index,time)=>{
    const rng=random(c.seed^Math.imul(index+1,0x85ebca6b));
    const z0=railZ(c,time)+LENS_Z;
    const points=[];
    for(const ray of rays) {
      const t=Math.max(ray.near,(z0-hi[2])/ray.dz);
      if(t>ray.far || t>(z0-lo[2])/ray.dz || t<25 || t>400 || (drop&&rng()<drop)) continue;
      const z=t+noise*(rng()*2-1);
      // Unproject into the calibrated chest coordinate system. +D = forward.
      points.push({pixel:ray.pixel,x:ray.dx*z,y:y0+ray.dy*z,d:ray.dz*z-LENS_Z});
    }
    const poseRng=random(c.seed+Math.imul(2654435761,index+1));
    return {time,cols,rows,points,pose:headAt(c,time)+poseError*(2*poseRng()-1)};
  };
}
