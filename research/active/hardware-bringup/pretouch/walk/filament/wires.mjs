// A controlled family to probe thickness and orientation. The segment
// crosses the head centre line in transverse projection. Both trajectories
// are straight. No contact approximation by a bounding box.
import {course as boxes} from '../sweep/stream.mjs';
import {capsule,gap} from '../sweep/capsule.mjs';
import {body} from '../../model.mjs';
import {random} from './gait.mjs';

export function wires(){
  const seed=1751111,r=random(seed),int=(a,b)=>a+Math.floor(r()*(b-a+1));
  const entries=[];
  for(let rep=0;rep<4;rep++)for(const band of [83,118,151])for(const ambient of [0,10,40])
    for(const rho of [.04,.10])for(const diameter of [.5,.8,1,2])for(const angle of [0,45,90]){
      const id=entries.length,side=r()<.5?-1:1,height=int(158,188),speed=band+int(-5,5);
      const rad=angle*Math.PI/180,dx=side*Math.cos(rad),dy=Math.sin(rad);
      const start=-int(1,3),end=int(26,54),s=int(208,315),radius=diameter/2;
      const h=height-13.5,delta=side*(10+radius+int(1,22))-dx*start;
      const kind=['walk','rough','walk','static'][rep];
      const unit={kind,ambient,gait:'mixed',offset:kind==='static'?0:int(-2500,2500)/1000,
        seed:int(1,2**30),wearSeed:int(1,2**30),moveSeed:int(1,2**30),auxSeed:int(1,2**30)};
      const scenes=[0,delta].map((shift,j)=>{
        const point=t=>[shift+dx*t,h+dy*t,s];
        const wire=capsule(point(start),point(end),radius,rho);
        return {id:2*id+j,group:'wire',family:angle+'°',positive:j===0,wire,
          spec:{scene:[],motion:'straight',cfg:{height,speed}}};
      });
      entries.push({id,scenes,unit});
    }
  return entries;
}

// First contact is exactly at s - (head frontal semi-axis + radius).
// The head's furthest point is on the segment normal. For a control,
// all projected body ellipses must be separated from the whole AABB.
const cache=new WeakMap();
export function course(scene){
  if(scene.group!=='wire')return boxes(scene);
  if(cache.has(scene))return cache.get(scene);
  const {wire,positive,spec}=scene;
  if(!wire?.segment||wire.segment.k!==0||spec.scene.length||spec.motion!=='straight')
    throw Error('Unsupported wire motion');
  const route=boxes({...scene,positive:false}),{height,speed}=route.cfg;
  const parts=body(height,0),head=parts.find(q=>q.id==='head');
  for(const part of parts){
    if(part===head&&positive)continue;
    const [x,y]=part.p;
    if(Math.abs(wire.x-x)<=part.r[0]+wire.w/2&&Math.abs(wire.y-y)<=part.r[1]+wire.h/2)
      throw Error('Ambiguous projected clearance');
  }
  if(positive){
    const {radius}=wire.segment;
    if(gap([0,head.p[1],wire.s-radius],wire.segment)>1e-6)
      throw Error('Filament does not cross centre');
  }
  const hit=positive?{t:(wire.s-head.r[2]-wire.segment.radius)/speed,id:wire.id,part:head.id}:null;
  const stop=hit?.t??route.stop;
  const result={...route,boxes:[wire],hit,stop,poses:route.poses.filter(p=>p.t<=stop+1e-8)};
  cache.set(scene,result);
  return result;
}
export function assignWire(q,objects){
  if(objects.length!==1||!objects[0].segment)throw Error('Expected a single wire');
  return q&&gap(q,objects[0].segment)<=6?objects[0].id:null;
}
