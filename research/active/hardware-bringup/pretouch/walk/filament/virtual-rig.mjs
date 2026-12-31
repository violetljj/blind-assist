// Reproject a displaced frame or camera BEFORE the grey raster. Only this
// synthetic fixture knows the body, the lens path and marker identities.
import assert from 'node:assert/strict';
import {basis} from '../sweep/optical.mjs';
import {inertialTrack} from '../sweep/imu.mjs';
import {images,fixture as f,frame,blocked,turn} from './marker-camera.mjs';
import {random} from './gait.mjs';
import {raster} from './pixels-camera.mjs';
import {extractSpots} from './pixels.mjs';

const dot=(p,q)=>p[0]*q[0]+p[1]*q[1]+p[2]*q[2];
const local=(axes,v)=>axes.map(a=>dot(a,v));
const diff=(p,q)=>p.map((x,i)=>x-q[i]);
const rest={lean:0,roll:0,yaw:0,pitch:0};

// Same nominal (zero optical scatter) geometry as images(...,'ideal').
// markX is frame translation in head coordinates. cameraX is translation
// of ONLY the upward camera along the mounting rail, relative to the IMU.
export function project(pose,lens,{markX=0,cameraX=0,roll=0}={}){
  const centre=[pose.lean,f.headY,0],rot=basis(pose);
  const {c,axes}=frame(lens,{x:0,y:0,s:0});
  const rail=basis(lens)[0];
  for(let i=0;i<3;i++)c[i]+=cameraX*rail[i];
  const eye=local(rot,diff(c,centre)),rim=basis({roll}),normal=turn(rot,rim[1]);
  const points=[];
  for(const side of [-1,1]){
    const mark=turn(rim,[side*f.halfSpan,0,f.markerZ]);
    mark[0]+=markX;
    if(blocked(eye,mark,[0,0,0],[10,13.5,11])||
      blocked(eye,mark,[0,-8.2,6.6],[6,4.1,3.1]))continue;
    const q=turn(rot,mark).map((v,i)=>v+centre[i]);
    if(blocked(c,q,[pose.lean*.5,12,0],[7,10,7]))continue;
    const ray=diff(q,c),[x,y,z]=local(axes,ray);
    if(z<=0)continue;
    const d=.9*f.f/z,u=f.w/2+f.f*x/z,v=f.h/2-f.f*y/z;
    if(dot(normal,ray)/Math.hypot(...ray)*d<3||
       u<d/2||u>=f.w-d/2||v<d/2||v>=f.h-d/2)continue;
    points.push({side,uv:[u,v]});
  }
  return points;
}

// Keep the nominal random drawing order, even when a point is out of view.
// In marker-camera.expose: two times (hide + 4u + 4v), then ghost, then flip.
function shuffled(centres,key){
  const r=random(key);
  for(let j=0;j<19;j++)r();
  return r()<.5?centres.reverse():centres;
}

export const faults=['room','mixed','backlit','blind',
  ...['left','right'].flatMap(s=>['start','fixed','slip','rail','roll','mask'].map(k=>k+'-'+s))];

export function render(poses,seed,unit){
  const source=images(poses,seed,{name:'ideal',unit});
  const lens=inertialTrack(unit.kind,unit.wearSeed,unit.offset);
  const r=random(seed^0x5681ac86),drift=[8*r()-4,8*r()-4];
  const buffer=new Uint8Array(f.w*f.h);
  const buses=Object.fromEntries(faults.map(k=>[k,{zero:[],packets:[]}]));
  function send({spots,...frame},i,atRest){
    const j=atRest?0:4*i,pose=atRest?rest:poses[j],camera=lens.at(pose.t??0);
    const order=atRest?(seed^0x17ab19)+i:(seed^0xfb310eb)+j;
    const key=(seed^Math.imul(atRest?-i-1:i+1,0x9e3779b9))|0;
    const projectRim=opts=>shuffled(project(pose,camera,opts),order);
    const nominal=projectRim({});
    assert.deepEqual(nominal.map(p=>p.uv),spots,'Inconsistent nominal projection');
    function capture(points,light='room',hide=0){
      // Move a masked dot completely outside the image. It still consumes
      // its random draws so the remaining dot has the same blur and noise.
      const centres=points.map(p=>hide===p.side||hide===2?[-80,-80]:p.uv);
      raster(centres,key,light,drift,buffer);
      return {...frame,spots:extractSpots(buffer)};
    }
    const room=capture(nominal),occluded=!atRest&&pose.t>=.6&&pose.t<1.4;
    const row={room,blind:occluded?capture(nominal,'room',2):room};
    for(const k of ['mixed','backlit'])row[k]=atRest?room:capture(nominal,k);
    for(const side of [-1,1]){
      const s=side<0?'-left':'-right';
      const fixed=capture(projectRim({markX:2*side}));
      row['fixed'+s]=fixed;
      row['roll'+s]=capture(projectRim({roll:6*side}));
      row['start'+s]=atRest?capture(shuffled(project({...rest,lean:2*side},camera),order)):room;
      row['mask'+s]=occluded?capture(nominal,'room',side):room;
      const k=atRest?0:Math.max(0,Math.min(1,(pose.t-.4)/.2));
      row['slip'+s]=k===0?room:k===1?fixed:capture(projectRim({markX:2*side*k}));
      row['rail'+s]=k===0?room:capture(projectRim({cameraX:2*side*k}));
    }
    for(const k of faults)buses[k][atRest?'zero':'packets'].push(row[k]);
  }
  for(const [i,p] of source.zero.entries())send(p,i,true);
  for(const [i,p] of source.packets.entries()){
    const jitter=r()<.5?0:1;
    if(r()<.02)continue;
    send({...p,arrival:p.t+(4+jitter)/60},i,false);
  }
  return buses;
}
