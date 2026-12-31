// Simulated upward monochrome camera. No tags, no foreground mask on the bus.
import {basis} from '../sweep/optical.mjs';
import {inertialTrack,estimator,sampleIMU} from '../sweep/imu.mjs';
import {bodySpecific} from '../sweep/body-imu.mjs';
import {turn,frame,fixture} from '../filament/marker-camera.mjs';
import {random} from '../filament/gait.mjs';

const W=96,H=72,F=fixture.f*W/fixture.w;
export const view=Object.freeze({w:W,h:H,f:F});
const dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
const byte=v=>Math.min(255,Math.max(0,v+.5))|0;

function rig(seed){
  const r=random(seed^0x583a1c91),dev=m=>(r()*2-1)*m;
  const optics={x:dev(.3),y:dev(.35),s:dev(.4),roll:dev(1.2),pitch:dev(1.5),yaw:dev(1)};
  const camera={optics,f:F*(1+dev(.018)),u:W/2+dev(.7),v:H/2+dev(.7)};
  const headY=fixture.headY+dev(2.5),skull=[10+dev(1),13.5+dev(1),11+dev(1)];
  const chin=[5.7+dev(.9),4+dev(.8),3.1+dev(.7)];
  const jaw=[dev(.55),-8.2+dev(.7),6.6+dev(.9)];
  const neck=[6.7+dev(1),10+dev(1),7+dev(1)];
  const zero={lean:dev(.5),roll:dev(1.5),pitch:dev(2),yaw:dev(3)};
  // Both contrast polarities occur. The same person and camera are used
  // across conditions. Values below are synthetic levels, not reflectances.
  const polarity=r()<.68?1:-1;
  const tone=polarity>0?157+dev(18):84+dev(18);
  return {camera,headY,skull,chin,jaw,neck,zero,polarity,tone,
    contrast:80+dev(25),low:26+dev(26),gradient:dev(21),ridge:dev(32),
    diagonal:dev(.5),sign:r()<.5?1:-1,phase:2*Math.PI*r()};
}

// First visible hit of each pixel ray against a rotated ellipsoid. Move the
// eye and 3 basis rays into unit sphere coordinates, then walk each scanline.
function layer(img,depth,c,axes,lens,centre,rot,radii,tone){
  const diff=centre.map((v,i)=>v-c[i]);
  const local=v=>rot.map((a,i)=>dot(v,a)/radii[i]);
  const [x,y,z]=local(diff),[a,b,d]=axes.map(local);
  const k=x*x+y*y+z*z-1,inv=1/lens.f;
  if(!(k>0))throw Error('Camera inside body');
  const ux=a[0]*inv,uy=a[1]*inv,uz=a[2]*inv;
  for(let j=0,i=0;j<H;j++){
    const u=(.5-lens.u)*inv,v=(lens.v-j-.5)*inv;
    let dx=d[0]+v*b[0]+u*a[0],dy=d[1]+v*b[1]+u*a[1],dz=d[2]+v*b[2]+u*a[2];
    for(let l=0;l<W;l++,i++,dx+=ux,dy+=uy,dz+=uz){
      const cross=x*dx+y*dy+z*dz,q=dx*dx+dy*dy+dz*dz;
      const det=cross*cross-k*q;
      if(det<=0||cross<=0)continue;
      const t=(cross-Math.sqrt(det))/q;
      if(t>=depth[i])continue;
      depth[i]=t;
      // Soft, directional shading in the local surface frame.
      img[i]=tone+14*(t*dx-x)-12*(t*dy-y)+9*(t*dz-z);
    }
  }
}

function draw(rig,pose,lens,t,key,condition,slide){
  const hard=condition==='hard',flip=condition==='flip'&&t>=.6;
  const {camera,headY,skull,jaw,chin,neck,tone,polarity,phase}=rig;
  const {axes,c}=frame(lens,camera.optics),rail=basis(lens)[0];
  for(let j=0;j<3;j++)c[j]+=slide*rail[j];
  const img=new Float32Array(W*H),depth=new Float32Array(W*H).fill(Infinity);
  const centre=[pose.lean,headY,0],rot=basis(pose);
  const muzzle=turn(rot,jaw).map((v,i)=>v+centre[i]);
  const neckCentre=[.5*pose.lean,12,0];
  const neckRot=basis({roll:-Math.atan2(pose.lean,headY)*180/Math.PI});
  const base=tone-polarity*(hard?rig.low:flip?-68:rig.contrast);
  const edge=W/2+rig.ridge+9*Math.sin(1.6*t+phase);
  const strip=H/2+14*Math.cos(t+phase);
  for(let j=0,i=0;j<H;j++)for(let l=0;l<W;l++,i++){
    const step=l>edge+(j-H/2)*rig.diagonal;
    const band=Math.abs(j-.23*l-strip)<3;
    img[i]=base+rig.gradient*(l/W-.5)+(step?1:-1)*(hard?25:8)+(band?(hard?-53:-22):0);
  }
  layer(img,depth,c,axes,camera,centre,rot,skull,tone);
  layer(img,depth,c,axes,camera,muzzle,rot,chin,tone-10);
  layer(img,depth,c,axes,camera,neckCentre,neckRot,neck,tone-25);
  // An image-plane strip approximates temporary near-lens occlusion. It is
  // independent of the locations of the head and detected edges.
  if(hard&&Math.sin(t*4+phase)>.2){
    const side=W/2+rig.sign*(21+8*Math.sin(t*3+phase));
    for(let j=0,i=0;j<H;j++)for(let l=0;l<W;l++,i++)
      if(Math.abs(l-side-(j-H/2)*.13)<6)img[i]=53+.48*j;
  }
  const pixels=new Uint8Array(W*H),noise=hard?19:9;
  const sideWeight=hard?.19:.115;
  const flicker=8*Math.sin(t*6+phase);
  let rng=key|1;
  for(let j=0,i=0;j<H;j++)for(let l=0;l<W;l++,i++){
    rng^=rng<<13;rng^=rng>>>17;rng^=rng<<5;
    const read=((rng&255)+(rng>>>8&255)+(rng>>>16&255)-382.5)*noise/255;
    const neighbours=img[l?i-1:i]+img[l<W-1?i+1:i]+img[j?i-W:i]+img[j<H-1?i+W:i];
    pixels[i]=byte(img[i]*(1-4*sideWeight)+neighbours*sideWeight+flicker+read);
  }
  return pixels;
}

export function silhouetteBus(poses,seed,{
  unit={kind:'walk',wearSeed:seed,offset:4},condition='room',railX=0,startLean=null
}={}){
  if(!Number.isInteger(seed)||!['room','hard','flip'].includes(condition)||
      !Number.isFinite(railX)||Math.abs(railX)>4||
      startLean!==null&&(!Number.isFinite(startLean)||Math.abs(startLean)>13))
    throw Error('Bad head camera configuration');
  if(!Array.isArray(poses)||!poses.length||poses.some((p,i)=>
    !['t','x','duck','lean','pitch','roll','yaw'].every(k=>Number.isFinite(p[k]))||
    Math.abs(p.t-i/60)>1e-7))throw Error('Expected 60 Hz head poses');
  const track=inertialTrack(unit.kind,unit.wearSeed,unit.offset);
  const measured=estimator(sampleIMU(bodySpecific(poses,track),unit.wearSeed));
  const fit=rig(seed),orientation=measured(0);
  const neutral={...fit.zero,lean:startLean??fit.zero.lean};
  const zero=Array.from({length:5},(_,i)=>({orientation,
    pixels:draw(fit,neutral,track.at(0),0,seed^Math.imul(i+1,0x356782ad),'room',0)}));
  const packets=[],r=random(seed^0x5681ac86);
  // Match the dropout and delivery draws of filament/pixels-camera.
  r();r();
  for(let i=0;i<poses.length;i+=4){
    const p=poses[i],t=p.t;
    const jitter=r()<.5?0:1;
    if(r()<.02)continue;
    const slide=railX*Math.max(0,Math.min(1,(t-.4)/.2));
    const pixels=draw(fit,p,track.at(t),t,seed^Math.imul(1+i/4,0x9e3779b9),condition,slide);
    packets.push({pixels,orientation:measured(t),t,arrival:t+(4+jitter)/60});
  }
  return {zero,packets};
}
