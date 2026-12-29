// Synthetic split-view test only. No real emitter or optical assembly.
// The bottom 16 zones view a single underside landmark INSTEAD of the path.
// Ideal isolator, no self-occlusion or distractors: generous feasibility test.
import {createOptical,basis} from '../sweep/optical.mjs';
import {inertialTrack} from '../sweep/imu.mjs';
import {slotLag} from '../sweep/acquisition.mjs';
import {gait} from './gait.mjs';
import {validate} from './shoot.mjs';

const rad=180/Math.PI,step=Math.tan(Math.PI/8)/4;
const dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
const plus=(a,b)=>a.map((v,i)=>v+b[i]);
const scale=(a,t)=>a.map(v=>v*t);
const minus=(a,b)=>plus(a,scale(b,-1));
const norm=a=>scale(a,1/Math.hypot(...a));
const world=(m,a)=>a.map((_,i)=>a[0]*m[0][i]+a[1]*m[1][i]+a[2]*m[2][i]);
const local=(m,a)=>m.map(v=>dot(v,a));
const patch={x:0,y:0,s:13,w:3.5,h:.2,d:2.5,rho:.75};
const target=[0,27.5,patch.s-16];
const degrees=([right,up,fwd])=>({pitch:Math.atan2(fwd[1],Math.hypot(fwd[0],fwd[2]))*rad,
  yaw:Math.atan2(fwd[0],fwd[2])*rad,roll:Math.atan2(right[1],up[1])*rad});

// Reflect the camera through the ideal plane, then express it relative to
// the moving head. A second reflection about the symmetric landmark's
// sagittal plane only restores handedness for the Euler-angle renderer.
export function foldGeometry(pitch){
  const line=norm([0,-3*step,1]),centre=scale(line,4);
  const outgoing=norm(minus(local(basis({pitch}),target),centre));
  const n=norm(minus(line,outgoing));
  const reflect=q=>minus(q,scale(n,2*dot(q,n)));
  const origin=scale(n,2*dot(n,centre));
  const axes=[[1,0,0],[0,1,0],[0,0,1]].map(reflect);
  return {reflect,origin,axes};
}

function virtual(p,w,frame){
  const chest=basis(w),head=basis(p);
  const toHead=v=>{
    const [x,y,s]=local(head,v);
    return [-x,y,s];
  };
  const centre=[w.dx-p.lean,-27.5+w.dy,16+w.ds];
  const [x,y,s]=toHead(plus(centre,world(chest,frame.origin)));
  return {x,y,s,t:p.t,...degrees(frame.axes.map(q=>toHead(world(chest,q))))};
}

export const pair=[-5,5].map(x=>({...patch,w:3,x}));
export function folded(track,u,opt,record,two=false){
  const mode=validate(opt),{hz,mount,slots,exposure,pitch,gain}=mode;
  if(mount!=='chest')throw Error('Split-view needs chest mount');
  const geometry=foldGeometry(pitch),poses=gait(track.poses,u.moveSeed,u.gait);
  const wear=inertialTrack(u.kind,u.wearSeed,u.offset+pitch-6);
  const sensor=createOptical({...track.cfg,slots,exposure,sub:mode.sub,quality:true,
    ambient:u.ambient,power:track.cfg.power*gain*.81,seed:u.seed},two?pair:[patch]);
  function at(t,i){
    t=Math.max(0,t);
    let j=i;
    while(j>0&&poses[j-1].t>t)j--;
    const b=poses[j],a=j?poses[j-1]:b,frac=j?(t-a.t)/(b.t-a.t):1;
    const v=k=>t===b.t?b[k]:a[k]+frac*(b[k]-a[k]);
    return virtual({t,lean:v('lean'),roll:v('roll'),pitch:v('pitch'),yaw:v('yaw')},wear.at(t),geometry);
  }
  const packets=[];
  for(const [index,frame] of record.frames.entries()){
    const i=index*60/hz,t=poses[i].t;
    if(t!==frame.raw.t)throw Error('Split clock mismatch');
    const samples=[];
    for(let slot=0;slot<4;slot++){
      const end=t-slotLag(slot,exposure);
      for(const k of [5,3,1])samples.push(at(end-exposure*.001*k/6,i));
    }
    const raw=sensor(at(t,i),index,samples);
    packets.push({t,depth:raw.depth.slice(48),signal:raw.signal.slice(48),...frame.measured});
  }
  return packets;
}

function pairCentre(points,yaw){
  // Ignore isolated dust, then split at the largest horizontal gap.
  const peak=Math.max(...points.map(q=>q.weight),0);
  const p=points.filter(q=>q.weight>.04*peak).sort((a,b)=>a.x-b.x);
  let cut=null,gap=0;
  for(let i=1;i<p.length;i++){
    const d=p[i].x-p[i-1].x;
    if(d>gap){cut=i;gap=d}
  }
  if(gap<3)return null;
  function centre(list){
    let x=0,z=0,w=0;
    for(const q of list){x+=q.weight*q.x;z+=q.weight*q.z;w+=q.weight}
    return {x:x/w,z:z/w};
  }
  const a=centre(p.slice(0,cut)),b=centre(p.slice(cut));
  const dx=b.x-a.x,dz=b.z-a.z,length=Math.hypot(dx,dz);
  if(dx<6.2||length>13.8)return null;
  return (a.x+b.x)/2+(yaw?patch.s*dz/length:0);
}
export function foldReader({pitch=6,delay=33,two=false,yaw=true}={}){
  const geometry=foldGeometry(pitch);
  let last=-Infinity,prior=-Infinity,measured=-Infinity,cm=0;
  return (now,packet=null)=>{
    if(!Number.isFinite(now)||now<=last)throw Error('Bad clock');
    last=now;
    if(packet){
      const {t,depth,signal}=packet,orientation=basis(packet);
      if(!Number.isFinite(t)||t<=prior||t+delay*.001>now+1e-8||depth?.length!==16||
          signal?.length!==16)throw Error('Bad folded sample');
      prior=t;
      const points=[];
      let sum=0,mass=0;
      for(let k=0;k<16;k++){
        const d=depth[k];
        if(!(d>=22&&d<=48&&signal[k]>0&&Number.isFinite(signal[k])))continue;
        const slope=[(k%8-3.5)*step,(3.5-((k+48)>>3))*step,1];
        const q=plus(geometry.origin,scale(geometry.reflect(slope),d));
        const [x,y,z]=world(orientation,q);
        if(y<19||y>36||Math.abs(x)>17||Math.abs(z+3)>10)continue;
        const weight=signal[k]*d*d;
        sum+=weight;mass+=x*weight;
        if(two)points.push({x,z,weight});
      }
      const value=two?pairCentre(points,yaw):sum>0?mass/sum:null;
      if(value!==null){cm=Math.max(-13,Math.min(13,value));measured=t}
    }
    const ok=now-measured<=.2+1e-8;
    return {ok,cm:ok?cm:0};
  };
}

export function replayFold(track,packets,opt,delay=33){
  const tick=foldReader({...opt,delay});
  let i=0;
  return track.poses.map(({t})=>tick(t,
    packets[i]&&packets[i].t+delay*.001<=t+1e-8?packets[i++]:null));
}
