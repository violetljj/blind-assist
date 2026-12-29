// Synthetic pixel fixture. Reuse the camera projection and occlusion model
// only. Add image-plane effects here instead of reusing centroid noise.
import {images} from './marker-camera.mjs';
import {replayMarkers} from './marker.mjs';
import {extractSpots} from './pixels.mjs';
import {random} from './gait.mjs';

export const conditions=Object.freeze([
  'clean','room','glare','backlit','smear','missing','blank','decoy','mixed'
]);
const W=320,H=240;
const clamp=x=>x<0?0:x>255?255:Math.round(x);
const sat=x=>x<0?0:x>1?1:x;

// Disc PSF with subpixel coverage. The moving patch traverses a single
// segment during exposure. Grey samples integrate both backing and dot.
function stamp(a,u,v,r,aspect,tone,dark,dx=0,dy=0){
  const pad=dark<0?r:2.13*r;
  const n=1+Math.ceil(Math.hypot(dx,dy));
  const margin=pad+Math.max(Math.abs(dx),Math.abs(dy))/2+1;
  const x0=Math.max(0,Math.floor(u-margin)),x1=Math.min(W,Math.ceil(u+margin));
  const y0=Math.max(0,Math.floor(v-margin)),y1=Math.min(H,Math.ceil(v+margin));
  for(let j=y0;j<y1;j++)for(let i=x0;i<x1;i++){
    const p=j*W+i,old=a[p];
    let sum=0;
    for(let k=0;k<n;k++){
      const t=(k+.5)/n-.5,x=i+.5-u-t*dx,y=(j+.5-v-t*dy)/aspect;
      const d=Math.sqrt(x*x+y*y);
      const base=dark<0?old:old+(dark-old)*sat(pad+.5-d);
      sum+=base+(tone-base)*sat(r+.5-d);
    }
    a[p]=clamp(sum/n);
  }
}

// Eight-bit background with shallow gradients, structured band edges,
// clipped highlights and additive noise, without a photo library.
function backdrop(a,key,lit){
  let k=(key|1)^0x21416127;
  const r=random(key^0x1efc1efc),start=r()*130;
  const edge=50+180*r(),slope=.8*r()-.4;
  const base=(lit?126:70)+r()*42,noise=lit?17:9;
  for(let j=0,p=0;j<H;j++){
    const row=base+(j-H/2)*.14;
    for(let i=0;i<W;i++,p++){
      k^=k<<13;k^=k>>>17;k^=k<<5;
      const z=(((k&255)+(k>>>8&255)+(k>>>16&255))/255-1.5);
      const high=i>edge+slope*j;
      const value=row+z*noise+(high?(lit?107:27):0);
      a[p]=clamp(Math.abs(j-.23*i-start)<4 ? .6*value : value);
    }
  }
}

export function raster(centres,key,condition,drift=[0,0],buffer=new Uint8Array(W*H)){
  if(!conditions.includes(condition))throw Error('Unknown light fixture');
  const r=random(key^0x182938ef);
  const mixed=condition==='mixed';
  const lit=condition==='backlit'||mixed&&r()<.33;
  const smear=condition==='smear'||mixed&&r()<.27;
  const glare=['glare','missing','blank'].includes(condition)||mixed&&r()<.4;
  backdrop(buffer,key,lit);
  // Distractors. A few are compact, most are broad and/or elliptical.
  const count=condition==='clean'?0:glare?8:1;
  for(let i=0;i<count;i++)
    stamp(buffer,r()*W,r()*H,1+4.4*r(),.4+r(),180+75*r(),-1);
  const truth=[];
  const missing=condition==='missing'||condition==='decoy'||mixed&&r()<.14;
  const drop=missing?Math.floor(r()*centres.length):-1;
  const theta=2*Math.PI*r(),length=smear?4+6*r():r()*1.8;
  const dx=length*Math.cos(theta),dy=length*Math.sin(theta);
  if(condition!=='blank')for(const [k,[x,y]] of centres.entries()){
    let u=x+drift[0],v=y+drift[1];
    if(k===drop){
      if(condition!=='decoy')continue;
      // Replacing a missing spot by a nearby visually identical reflection is
      // an adversarial ambiguity. It is NOT labelled as a physical marker.
      u+=r()<.5?-18:18;
    }
    const radius=2.25+.95*r(),aspect=.7+.28*r();
    const bright=lit?64+75*r():192+56*r(),dark=lit?22+32*r():13+26*r();
    stamp(buffer,u,v,radius,aspect,bright,dark,dx,dy);
    if(k!==drop)truth.push([u,v]);
  }
  // Some highlights fall over the targets, after they were painted.
  if(glare)for(let i=0;i<3;i++)
    stamp(buffer,r()*W,r()*H,1.5+6*r(),.45+r(),236+19*r(),-1);
  // Quantisation + read noise affects foreground as well.
  let n=(key|1)^0x556f28;
  for(let i=0;i<buffer.length;i++){
    n^=n<<13;n^=n>>>17;n^=n<<5;
    buffer[i]=clamp(buffer[i]+((n&255)+(n>>>8&255)-255)*(lit ? .085 : .045));
  }
  return {buffer,truth};
}

export function pixelBuses(poses,seed,profile,readers,record=null){
  const options=typeof profile==='string'?{name:profile}:profile;
  const {name='normal',unit}=options;
  if(!['ideal','normal','stress'].includes(name))throw Error('Bad transport profile');
  const light=options.light??(name==='stress'?'mixed':'room');
  if(!conditions.includes(light))throw Error('Bad image fixture');
  const source=images(poses,seed,{name:'ideal',unit});
  const r=random(seed^0x5681ac86),drift=[8*r()-4,8*r()-4];
  const buses=readers.map(()=>({zero:[],packets:[]}));
  const scratch=new Uint8Array(W*H);
  function convert({spots,...frame},i,rest){
    const key=(seed^Math.imul(i+1,0x9e3779b9))|0;
    // Rest calibration in steady light even when the path changes lighting.
    // No original marks are present in the blank negative sequence.
    const {buffer,truth}=raster(spots,key,rest&&!['blank','clean'].includes(light)?'room':light,
      drift,scratch);
    for(const [j,read] of readers.entries()){
      const packet={...frame,spots:read(buffer)};
      const target=rest?buses[j].zero:buses[j].packets;
      target.push(packet);
      if(record)record(j,packet,truth,rest);
    }
  }
  for(const [i,packet] of source.zero.entries())convert(packet,-i-2,true);
  for(const [i,packet] of source.packets.entries()){
    const jitter=r()<.5?0:1,skip=r();
    const late=name==='stress';
    if(name!=='ideal'&&skip<(late ? .07 : .02))continue;
    const delay=name==='ideal'?0:((late?7:4)+jitter)/60;
    convert({...packet,arrival:packet.t+delay},i,false);
  }
  return buses;
}

export function pixelMarker(poses,seed,profile='normal'){
  const [bus]=pixelBuses(poses,seed,profile,[extractSpots]);
  return replayMarkers(bus,poses.length);
}
