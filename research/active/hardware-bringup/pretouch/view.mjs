// Visual layer only. The sensor and the continuous contact solver never read the scene graph.
import * as T from 'three';
import {OrbitControls} from 'three/examples/jsm/controls/OrbitControls.js';
import {body,headAt,railZ,lensY,LENS_Z,block} from './model.mjs';

const cream=0xdee6df,ink=0x263336,steel=0x55666a,accent=0xf39535,cyan=0x44ddcf;
function group(parent,x=0,y=0,z=0) {
  const g=new T.Group();g.position.set(x,y,z);parent.add(g);return g;
}
function mesh(parent,geo,color,x,y,z,metalness=.16,roughness=.54) {
  const mat=color.isMaterial?color:new T.MeshStandardMaterial({color,metalness,roughness});
  const a=new T.Mesh(geo,mat);a.position.set(x,y,z);a.castShadow=true;a.receiveShadow=true;parent.add(a);return a;
}
function box(p,w,h,d,c,x,y,z,metal){
  return mesh(p,new T.BoxGeometry(w,h,d),c,x,y,z,metal);
}
function cyl(p,r,h,c,x,y,z,axis='y',metal){
  const v=mesh(p,new T.CylinderGeometry(r,r,h,40),c,x,y,z,metal);
  if(axis==='x') v.rotation.z=Math.PI/2;
  if(axis==='z') v.rotation.x=Math.PI/2;
  return v;
}
function glow(c){return new T.MeshBasicMaterial({color:c})}
function lines(p,points,color,opacity=1){
  const mat=new T.LineBasicMaterial({color,opacity,transparent:opacity<1,depthWrite:false});
  const m=new T.LineSegments(new T.BufferGeometry().setFromPoints(points.map(a=>new T.Vector3(...a))),mat);
  p.add(m);return m;
}
function rig(scene){
  const floor=mesh(scene,new T.PlaneGeometry(5600,5600),0x18292f,0,-.25,0,.04,.93);
  floor.rotation.x=-Math.PI/2;floor.castShadow=false;
  const grid=new T.GridHelper(3400,136,0x446169,0x32444c);
  grid.material.transparent=true;grid.material.opacity=.48;scene.add(grid);
  for(const side of [-1,1]){
    box(scene,5,2.2,770,ink,24*side,1,60);
    box(scene,2,1,770,steel,24*side,2.4,60,.65);
    box(scene,.6,.25,720,0x41716e,31*side,.02,60);
  }
  const ticks=[];
  for(let i=-250;i<376;i+=5){
    const len=i%50===0?10:i%10===0?5:2;
    ticks.push([-34,.25,i],[-34-len,.25,i]);
  }
  lines(scene,ticks,0x81a4a8,.85);
  lines(scene,[[-130,.2,0],[130,.2,0]],accent,.88);
  for(let z=-200;z<330;z+=50){
    lines(scene,[[-4,.2,z],[0,.2,z-4],[0,.2,z-4],[4,.2,z]],cyan,.5);
  }
  box(scene,45,5,44,ink,126,2.5,0);
  box(scene,33,2,30,steel,126,6,0);
  box(scene,9,215,10,steel,126,113,0,.55);
  for(let a=0;a<2;a++)box(scene,.95,209,1,ink,123+a*6,114,-5);
  box(scene,10,3,11,accent,126,222,0);
  for(let y=12;y<220;y+=5)box(scene,y%10===0?4:2,.48,.5,cream,126,y,-5.22);
}
function carriage(world) {
  const sled=group(world);
  box(sled,62,6,45,ink,0,6,0);box(sled,57,2,40,steel,0,10,0);
  box(sled,38,1,1,glow(cyan),0,7,-22.6);
  for(const s of [-1,1]){
    box(sled,12,3,43,0x34464a,s*24,3,0);
    cyl(sled,1.7,1,ink,s*24,11,-15);
    cyl(sled,1.7,1,ink,s*24,11,15);
  }
  cyl(sled,11,7,ink,0,14,0);
  cyl(sled,7,50,steel,0,39,0,'y',.7);
  for(const y of [20,54,62])cyl(sled,7.5,2,ink,0,y,0);
  const mast=cyl(sled,4,1,0x92a8aa,0,65,0,'y',.8);
  const top=group(sled);
  cyl(top,7,10,ink,0,-82,0);
  cyl(top,8,2,accent,0,-81,0);
  for(const k of [-1,1])box(top,3,19,4,ink,k*11,-69,0);
  const shapes={};
  for(const {id,r} of body(0,0)){
    const shell=mesh(top,new T.SphereGeometry(1,50,32),id==='neck'?ink:cream,0,0,0,.08,.37);
    shell.scale.set(...r);
    shapes[id]=shell;
  }
  const face=group(top),lens=group(top,0,-41,LENS_Z);
  // A narrow optical strip on the mechanical head and circular crash-test fiducials.
  const band=mesh(face,new T.SphereGeometry(1,56,8,0,Math.PI*2,1.39,.275),ink,0,0,0);
  band.scale.set(10.06,13.56,11.06);
  for(const sign of [-1,1]){
    cyl(face,3.25,.54,ink,sign*9.86,.6,0,'x');
    cyl(face,2.65,.16,accent,sign*10.16,.6,0,'x');
    for(let n=0;n<2;n++){
      const q=mesh(face,new T.CircleGeometry(2.64,16,n*Math.PI,Math.PI/2),ink,sign*10.26,.6,0);
      q.rotation.y=sign*Math.PI/2;
    }
    cyl(top,4,.65,steel,sign*25.8,-39,0,'x');
    cyl(top,3,.8,ink,sign*25.99,-39,0,'x');
    cyl(top,1.8,.85,accent,sign*26.02,-39,0,'x');
  }
  box(top,5,14,4,ink,0,-49,-11.5);
  box(lens,15,5,6,ink,0,0,3);box(lens,12,3,.12,0x07141a,0,0,0);
  for(const k of [-1,1])cyl(lens,1.1,.25,glow(cyan),k*4,0,-.1,'z');
  cyl(lens,.8,.25,steel,0,0,-.1,'z');
  const outline=[];
  const verts=[];
  const x=190*Math.tan(43.5*Math.PI/180),y=190*Math.tan(29*Math.PI/180);
  const corners=[[-x,-y,-190],[x,-y,-190],[x,y,-190],[-x,y,-190]];
  for(let i=0;i<4;i++){
    const a=corners[i],b=corners[(i+1)%4];
    outline.push([0,0,0],a,a,b);verts.push(0,0,0,...a,...b);
  }
  const cone=group(lens);
  lines(cone,outline,cyan,.45);
  const fanGeometry=new T.BufferGeometry();
  fanGeometry.setAttribute('position',new T.Float32BufferAttribute(verts,3));
  const fan=new T.Mesh(fanGeometry,new T.MeshBasicMaterial({color:cyan,side:T.DoubleSide,opacity:.048,transparent:true,depthWrite:false}));
  cone.add(fan);
  return (c,t,lit,show)=>{
    sled.position.z=railZ(c,t);
    const shift=headAt(c,t);
    top.position.y=c.height;
    mast.scale.y=c.height-145; mast.position.y=60+mast.scale.y/2;
    for(const part of body(0,shift)){
      const shell=shapes[part.id];shell.position.set(...part.p);
      shell.material.emissive.set(lit===part.id?0xc0340f:0);
    }
    face.position.set(shift,-13.5,0);
    lens.rotation.x=c.pitch*Math.PI/180;
    cone.visible=show;
  };
}
function arm(world) {
  const arm=group(world);
  const foam=box(arm,1,1,1,accent,0,0,0,.05);
  const end=box(arm,1,1,1,0xffca6a,0,0,0);
  const bands=[0,1,2].map(()=>box(arm,2,1,1,ink,0,0,0));
  const clamp=box(arm,13,1,1,0x303d42,126,0,0);
  const bolt=cyl(arm,2.2,1,accent,126,0,0,'z');
  return c=>{
    arm.position.set(0,c.level,-c.depth/2);
    foam.position.x=(125+c.edge)/2;foam.scale.set(125-c.edge,c.thick,c.depth);
    end.position.x=c.edge+.5;end.scale.set(1,c.thick+.05,c.depth+.05);
    bands.forEach((a,i)=>{a.position.x=c.edge+4+i*4;a.scale.set(1,c.thick+.12,c.depth+.12)});
    clamp.scale.set(1,c.thick+9,c.depth+10);clamp.position.z=2;bolt.position.z=-c.depth/2-3.2;
  };
}

export function stage(canvas){
  const renderer=new T.WebGLRenderer({canvas,antialias:true,alpha:false,powerPreference:'low-power'});
  renderer.setPixelRatio(Math.min(devicePixelRatio,1.65));
  renderer.shadowMap.enabled=true;renderer.shadowMap.type=T.PCFSoftShadowMap;
  const world=new T.Scene();world.background=new T.Color(0x101e24);
  world.fog=new T.FogExp2(0x101e24,.00082);
  world.add(new T.HemisphereLight(0xe0f2ff,0x8495a2,1.72));
  const key=new T.DirectionalLight(0xfff2da,2.75);key.position.set(-185,390,-180);key.castShadow=true;
  Object.assign(key.shadow.camera,{left:-380,right:380,top:370,bottom:-370,far:1100});
  key.shadow.mapSize.set(1024,1024);key.shadow.bias=-.00035;key.shadow.normalBias=.21;world.add(key);
  const rim=new T.DirectionalLight(0x83d8ff,2.8);rim.position.set(240,150,320);world.add(rim);
  const camera=new T.OrthographicCamera(-240,240,140,-140,1,3800);
  const controls=new OrbitControls(camera,canvas);
  controls.enablePan=false;controls.minZoom=.55;controls.maxZoom=3.8;
  controls.minPolarAngle=.075;controls.maxPolarAngle=Math.PI*.50;
  rig(world);
  const move=carriage(world),position=arm(world);
  const mark=group(world);
  mesh(mark,new T.SphereGeometry(2.5,24,16),glow(0xff4e38),0,0,0);
  const halo=mesh(mark,new T.TorusGeometry(6,.55,8,50),glow(0xff6645),0,0,0);
  halo.material.depthTest=false;halo.renderOrder=10;
  const render=()=>{halo.quaternion.copy(camera.quaternion);renderer.render(world,camera)};
  controls.addEventListener('change',render);
  function angle(mode){
    const dirs={iso:[-390,169,-335],side:[-550,34,-10],front:[0,20,-550],top:[-1,550,-55]};
    camera.zoom=1;camera.position.set(...dirs[mode]).add(controls.target);
    camera.updateProjectionMatrix();controls.update();render();
  }
  function resize(){
    const w=canvas.clientWidth,h=canvas.clientHeight;
    if(!w||!h)return;
    renderer.setSize(w,h,false);
    const f=Math.max(137,208*h/w);
    Object.assign(camera,{top:f,bottom:-f,right:f*w/h,left:-f*w/h});
    camera.updateProjectionMatrix();render();
  }
  new ResizeObserver(resize).observe(canvas);
  resize();angle('iso');
  return {angle,paint(trial,t,show){
    const {config:c,hit}=trial;
    const active=hit&&t>=hit.time-1e-7&&t<=hit.time+.01;
    const focus=new T.Vector3(10,99,railZ(c,t)*.49-c.depth*.18);
    camera.position.add(focus.clone().sub(controls.target));controls.target.copy(focus);
    position(c);move(c,t,active?hit.part:null,show);
    mark.visible=!!active;
    if(active)mark.position.set(...hit.point);
    render();
  }};
}

// A metrically scaled section remains usable if WebGL is unavailable.
export function sections(canvas){
  const ctx=canvas.getContext('2d');
  let view='front',last;
  function paint(trial,t,show){
    last=[trial,t,show];
    const w=canvas.width=canvas.clientWidth*2,h=canvas.height=canvas.clientHeight*2;
    const c=trial.config,side=view==='side',scale=Math.min(w/(side?470:195),h/170);
    const ref=railZ(c,t);
    const xx=v=>w/2+scale*(v-(side?(ref-c.depth)*.5:0)),yy=v=>h*.51-(v-145)*scale;
    ctx.fillStyle='#17272e';ctx.fillRect(0,0,w,h);
    for(const {p,r,id} of body(c.height,headAt(c,t))){
      ctx.beginPath();ctx.ellipse(xx(side?ref:p[0]),yy(p[1]),scale*r[side?2:0],scale*r[1],0,0,2*Math.PI);
      ctx.fillStyle=trial.hit?.part===id&&Math.abs(trial.hit.time-t)<.01?'#ff6845':'#deeceb';ctx.fill();
      ctx.strokeStyle='#34515c';ctx.stroke();
    }
    const {lo,hi}=block(c);
    ctx.fillStyle='#ffa34baa';ctx.fillRect(xx(side?lo[2]:lo[0]),yy(hi[1]),scale*(side?c.depth:hi[0]-lo[0]),scale*c.thick);
    ctx.fillStyle='#4edfc3';ctx.fillRect(xx(side?ref+LENS_Z:0)-10,yy(lensY(c.height))-5,20,10);
  }
  new ResizeObserver(()=>{if(last)paint(...last)}).observe(canvas);
  return {paint,angle(v){view=v;if(last)paint(...last)}};
}
