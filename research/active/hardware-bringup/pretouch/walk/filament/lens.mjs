// Calibration sensitivity on a straight tabletop slide, independent of
// the illumination/occlusion/gait study. Uses synthetic JPEG images only.
import {createInterface} from 'node:readline';
import {spawn} from 'node:child_process';
import {fileURLToPath} from 'node:url';
import {extractSpots} from './pixels.mjs';
import {locate} from './marker.mjs';
import {fixture} from './marker-camera.mjs';

export function rectify([u,v],{width,focal,fish}){
  const a=(u-160)*width/320/focal,b=(v-120)*width/320/focal;
  const r=Math.hypot(a,b),c=fish&&r>0?Math.tan(r)/r:1;
  return [160+fixture.f*a*c,120+fixture.f*b*c];
}
export function evaluate(row){
  const frame=Buffer.from(row.pixels,'base64');
  const raw=extractSpots(frame),spots=raw.map(pt=>rectify(pt,row));
  const cm=locate({orientation:{pitch:10,yaw:0,roll:0},spots});
  // Only the scoring side accesses true centres or lateral position.
  const truth=row.truth.map(([x,y])=>[160+(x-320)*320/row.width,120+(y-240)*320/row.width]);
  const accepted=cm!==null,two=truth.length===2;
  if(!two)return {single:1,wrong:+accepted};
  const close=(a,b)=>Math.hypot(a[0]-b[0],a[1]-b[1])<=2;
  const pair=raw.length===2&&((close(raw[0],truth[0])&&close(raw[1],truth[1]))||
    (close(raw[0],truth[1])&&close(raw[1],truth[0])));
  const e=accepted?Math.abs(cm-row.cm):0;
  return {n:1,inFrame:+truth.every(([x,y])=>x>=8&&x<312&&y>=8&&y<232),
    identified:+pair,assigned:+accepted,good:+(accepted&&pair&&e<=3),error:e};
}

if(import.meta.main){
  const source=spawn('python',['-B',fileURLToPath(new URL('lens_fixture.py',import.meta.url))],
    {stdio:['ignore','pipe','inherit'],windowsHide:true});
  const done=new Promise((resolve,reject)=>{
    source.once('error',reject);source.once('close',resolve);
  });
  const data={};
  let count=0;
  try{
    for await(const s of createInterface({input:source.stdout})){
      const row=JSON.parse(s),out=evaluate(row);
      const name=[row.lens,row.mode,row.mm].join('/');
      const entry=data[name]??={width:row.width};
      for(const [k,n] of Object.entries(out))entry[k]=(entry[k]??0)+n;
      count++;
    }
    if(await done!==0||count!==3240)throw Error('Incomplete synthetic bench');
  }finally{
    if(source.exitCode===null)source.kill();
  }
  console.log(JSON.stringify({count,frames:count/3,data}));
}
