// Crash rig and lens models. Decorative parts are not sampled or scored.
import * as T from 'three';
import {body} from '../model.mjs';

const dark=0x203039,alloy=0x728989,white=0xd6e3de,teal=0x60ffe1,orange=0xffa142;
const deg=Math.PI/180;
export function add(parent,child,x=0,y=0,z=0){
  child.position.set(x,y,z);parent.add(child);return child;
}
export const group=(p,...pos)=>add(p,new T.Group(),...pos);
export const basic=(color,params)=>new T.MeshBasicMaterial({color,...params});
function solid(p,shape,color,x,y,z,metalness=.15){
  const mat=color.isMaterial?color:new T.MeshStandardMaterial({color,metalness,roughness:.45});
  const object=add(p,new T.Mesh(shape,mat),x,y,z);
  object.castShadow=true;return object;
}
const box=(p,w,h,d,...args)=>solid(p,new T.BoxGeometry(w,h,d),...args);
function piston(p,r,h,color,x,y,z,axis='y'){
  const obj=solid(p,new T.CylinderGeometry(r,r,h,32),color,x,y,z,.55);
  if(axis==='x')obj.rotation.z=Math.PI/2;
  if(axis==='z')obj.rotation.x=Math.PI/2;
  return obj;
}
export function lines(p,flat,color,opacity=1){
  const geo=new T.BufferGeometry();
  geo.setAttribute('position',new T.Float32BufferAttribute(flat,3));
  return add(p,new T.LineSegments(geo,new T.LineBasicMaterial({
    color,opacity,transparent:opacity<1,depthWrite:false
  })));
}

export function surrogate(parent){
  const base=group(parent),upper=group(base);
  piston(base,27,3,dark,0,3,0);
  piston(base,26,1.4,basic(teal),0,5,0);
  piston(base,27,4,0x40545b,0,7,0);
  piston(base,20,2,dark,0,10,0);
  piston(base,12,5,alloy,0,13,0);
  const jacket=piston(base,7,1,dark);
  const post=piston(base,4.8,1,alloy);
  const joint=piston(base,8,3,orange);
  piston(upper,9,10,dark,0,-80,0);
  piston(upper,10,2,alloy,0,-84,0);
  const shapes={};
  for(const {id,r} of body(0,0)){
    const shell=solid(upper,new T.SphereGeometry(1,44,28),id==='neck'?dark:white);
    shell.scale.set(...r);shapes[id]=shell;
  }
  const mask=group(upper),light=basic(teal);
  const visor=solid(mask,new T.SphereGeometry(1,52,10,0,Math.PI*2,1.28,.48),dark);
  visor.scale.set(10.08,13.58,11.08);
  for(const side of [-1,1]){
    const x=side*9.84;
    piston(mask,3.2,.8,dark,x,0,0,'x');
    piston(mask,2.6,.16,orange,x+side*.46,0,0,'x');
    for(const start of [0,Math.PI]){
      const target=solid(mask,new T.CircleGeometry(2.59,12,start,Math.PI/2),dark,x+side*.56,0,0);
      target.rotation.y=side*Math.PI/2;
    }
    const strip=box(mask,3.2,.62,.36,light,side*3,.4,-10.56);
    strip.rotation.y=-side*.34;
    piston(upper,4.4,1,dark,side*25.6,-39,0,'x');
    piston(upper,3.2,.5,alloy,side*26,-39,0,'x');
    piston(upper,1.8,.4,orange,side*26.3,-39,0,'x');
  }
  box(upper,8,17,3,dark,0,-52,11.9);
  for(let y=-49;y>-56;y-=2)box(upper,5,.7,.4,light,0,y,13.5);
  return (pose,h,hit,visible)=>{
    base.visible=visible;
    base.position.set(pose.x,0,-pose.s);
    const height=h-pose.duck;
    upper.position.y=height;
    const length=Math.max(2,height-96);
    jacket.scale.y=length*.63;jacket.position.y=14+length*.315;
    post.scale.y=length*.45;post.position.y=14+length*.825;
    joint.position.y=14+length*.63;
    for(const part of body(0,pose.lean)){
      const shell=shapes[part.id];
      shell.position.set(...part.p);
      shell.material.emissive.set(hit?.part===part.id?0xe53f1e:0);
    }
    mask.position.set(pose.lean,-13.5,0);
  };
}

export function sensor(parent){
  const pivot=group(parent),housing=group(pivot),cone=group(pivot);
  box(housing,13,4.2,5,dark,0,0,2.45);
  box(housing,11,3,.3,0x09191e,0,0,-.1);
  const lens=basic(teal);
  for(const x of [-4,4])piston(housing,1,.25,lens,x,0,-.34,'z');
  piston(housing,.72,.32,alloy,0,0,-.34,'z');
  const corners=[[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1]];
  const sides=[],borders=[];
  for(let i=0;i<4;i++){
    const a=corners[i],b=corners[(i+1)%4];
    borders.push(0,0,0,...a,...a,...b);sides.push(0,0,0,...a,...b);
  }
  lines(cone,borders,teal,.5);
  const geometry=new T.BufferGeometry();
  geometry.setAttribute('position',new T.Float32BufferAttribute(sides,3));
  add(cone,new T.Mesh(geometry,basic(teal,{opacity:.045,transparent:true,side:T.DoubleSide,depthWrite:false})));
  return (camera,show,eye)=>{
    pivot.visible=!!camera;
    if(!camera)return;
    const {x,y,s,pitch,fov,vfov}=camera;
    pivot.position.set(x,y,-s);pivot.rotation.x=deg*pitch;
    housing.visible=!eye;cone.visible=show;
    // Illustrative cross section at 180 cm optical depth, not a range cutoff.
    cone.scale.set(Math.tan(fov*deg/2)*180,Math.tan(vfov*deg/2)*180,180);
  };
}
