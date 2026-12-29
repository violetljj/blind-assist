// Display only. World points [right, up, forward] are in cm; Three's Z is reversed.
import * as T from 'three';
import {OrbitControls} from 'three/examples/jsm/controls/OrbitControls.js';
import {studio,padding} from './world-set.mjs';
import {add,group,basic,lines,surrogate,sensor} from './world-rig.mjs';

function release(root){
  const resources=new Set();
  root.traverse(obj=>{
    if(obj.geometry)resources.add(obj.geometry);
    if(obj.material){
      resources.add(obj.material);
      if(obj.material.map)resources.add(obj.material.map);
    }
  });
  for(const item of resources)item.dispose();
  root.removeFromParent();
}

function obstacle(parent,map){
  const unit=group(parent),block=group(unit);
  const foam=add(block,new T.Mesh(new T.BoxGeometry(),
    new T.MeshStandardMaterial({map,roughness:.78})));
  foam.castShadow=true;
  const boundary=add(block,new T.LineSegments(new T.EdgesGeometry(foam.geometry),
    new T.LineBasicMaterial({color:0xffcf82,transparent:true,opacity:.65})));
  const wires=lines(unit,[-.37,0,0,-.37,1,0,.37,0,0,.37,1,0],0x99aeb1,.44);
  const outline=lines(unit,[-.5,0,-.5,.5,0,-.5,.5,0,-.5,.5,0,.5,
    .5,0,.5,-.5,0,.5,-.5,0,.5,-.5,0,-.5],0xffa142,.5);
  const pad=add(unit,new T.Mesh(new T.PlaneGeometry(),
    basic(0xffa142,{transparent:true,opacity:.1,depthWrite:false})));
  pad.rotation.x=-Math.PI/2;
  const bounds=new T.Box3();
  let id;
  return {pick(ray,target){
    return unit.visible&&ray.intersectBox(bounds,target)?id:null;
  },place(o){
    unit.visible=!!o;if(!o)return;
    id=o.id;
    unit.position.set(o.x,0,-o.s);
    block.scale.set(o.w,o.h,o.d);block.position.y=o.y;
    const top=o.y+o.h/2;
    wires.position.y=top;wires.scale.set(o.w,330-top,1);
    outline.scale.set(o.w,1,o.d);outline.position.y=.32;
    pad.scale.set(o.w,o.d,1);pad.position.y=.25;
    bounds.min.set(o.x-o.w/2,o.y-o.h/2,-o.s-o.d/2);
    bounds.max.set(o.x+o.w/2,top,-o.s+o.d/2);
  },paint(selected,hit,occludes){
    if(!unit.visible)return;
    const hot=hit?.id===id,active=selected===id;
    const faded=occludes(bounds);
    if(foam.material.transparent!==faded){
      foam.material.transparent=faded;foam.material.depthWrite=!faded;foam.material.needsUpdate=true;
    }
    foam.material.opacity=faded ? .36 : 1;
    foam.material.emissive.set(hot?0xd22a0a:active?0x5b2204:0);
    boundary.material.color.set(hot?0xff5c42:active?0xffecad:0xffbd70);
    boundary.material.opacity=active||hot ? 1 : .46;
    outline.material.opacity=active||hot ? .95 : .42;
    pad.material.opacity=active||hot ? .16 : .055;
  }};
}

function samples(parent){
  const geo=new T.BufferGeometry();
  const dots=add(parent,new T.Points(geo,new T.PointsMaterial({
    size:3.3,sizeAttenuation:false,color:0x72ffe2,transparent:true,opacity:.92
  })));
  dots.frustumCulled=false;
  let pos;
  return (enabled,points)=>{
    dots.visible=enabled&&!!points?.length;
    if(!dots.visible)return;
    if(!pos||pos.count<points.length){
      if(pos)geo.dispose();
      pos=new T.BufferAttribute(new Float32Array(Math.max(points.length,4096)*3),3);
      pos.setUsage(T.DynamicDrawUsage);geo.setAttribute('position',pos);
    }
    for(let i=0;i<points.length;i++){
      const [x,y,s]=points[i];pos.setXYZ(i,x,y,-s);
    }
    pos.needsUpdate=true;geo.setDrawRange(0,points.length);
  };
}

function contactMarker(parent){
  const reticle=group(parent);
  const ring=add(reticle,new T.Mesh(new T.RingGeometry(5.1,6.1,48),
    basic(0xff6242,{depthTest:false,depthWrite:false,transparent:true})));
  const core=add(reticle,new T.Mesh(new T.CircleGeometry(1.65,24),
    basic(0xfff7ce,{depthTest:false,depthWrite:false,transparent:true})));
  core.renderOrder=ring.renderOrder=12;
  return reticle;
}

export function createWorld(canvas){
  const renderer=new T.WebGLRenderer({canvas,antialias:true,powerPreference:'low-power'});
  renderer.setPixelRatio(Math.min(1.6,devicePixelRatio));
  renderer.shadowMap.enabled=true;renderer.shadowMap.type=T.PCFSoftShadowMap;
  const scene=new T.Scene();
  scene.background=new T.Color(0x101d26);
  scene.fog=new T.FogExp2(0x101d26,.00091);
  scene.add(new T.HemisphereLight(0xe5f4ff,0x7f929c,1.8));
  const key=add(scene,new T.DirectionalLight(0xfff2d9,2.65),250,550,160);
  scene.add(key.target);key.castShadow=true;
  Object.assign(key.shadow.camera,{left:-350,right:350,top:350,bottom:-350,near:5,far:1360});
  key.shadow.mapSize.set(1024,1024);key.shadow.normalBias=.22;key.shadow.bias=-.00025;
  add(scene,new T.DirectionalLight(0x80e2ff,2.25),-240,105,-320);
  const zone=group(scene),blocks=[],map=padding();
  const move=surrogate(scene),lenses=[sensor(scene),sensor(scene)];
  const cloud=samples(scene),mark=contactMarker(scene);
  const perspective=new T.PerspectiveCamera(33,2,.4,3600);
  const section=new T.OrthographicCamera(-260,260,132,-132,.4,3200);
  let camera=perspective;
  const controls=new OrbitControls(camera,canvas);
  controls.minZoom=.65;controls.maxZoom=3.5;
  controls.enablePan=false;controls.minDistance=98;controls.maxDistance=1070;
  controls.minPolarAngle=.05;controls.maxPolarAngle=Math.PI/2;
  let mode='iso',room,cfg,pose,options,disposed=false;
  const focus=new T.Vector3(),at=new T.Vector3(),direction=new T.Vector3();
  const sight=[new T.Ray(),new T.Ray(),new T.Ray()];
  const distances=[0,0,0];
  // Ghost foreground obstacles across the dummy, except in first-person mode.
  function aim(i,x,y){
    const ray=sight[i];
    at.set(x,y,-pose.s);
    if(camera===section){
      ray.direction.copy(direction);
      ray.origin.copy(at).addScaledVector(direction,-camera.position.distanceTo(controls.target));
    }else{
      ray.origin.copy(camera.position);ray.direction.subVectors(at,camera.position).normalize();
    }
    distances[i]=ray.origin.distanceToSquared(at);
  }
  function occludes(bounds){
    return mode!=='eye'&&sight.some((ray,i)=>ray.intersectBox(bounds,at)!==null&&
      ray.origin.distanceToSquared(at)<distances[i]);
  }
  function render(){
    if(disposed||!pose)return;
    camera.getWorldDirection(direction);
    const h=cfg.height-pose.duck;
    aim(0,pose.x+pose.lean,h-13.5);aim(1,pose.x,h-39);aim(2,pose.x,h-61);
    if(zone.visible)for(const block of blocks)block.paint(options.selected,options.hit,occludes);
    mark.quaternion.copy(camera.quaternion);
    renderer.render(scene,camera);
  }
  function follow(){
    const {x,s,lean,duck}=pose;
    if(mode==='eye'){
      camera.position.set(x+lean,cfg.height-duck-12,-s);
      camera.rotation.set(-.06,0,0);
    }else if(mode==='follow'){
      camera.position.set(x-66,cfg.height+24,-s+180);
      camera.lookAt(x+10,cfg.height-57,-s-130);
    }else{
      focus.set(x*.78,(cfg.height+24)*.5,-s-(mode==='front'?0:85));
      camera.position.add(focus).sub(controls.target);
      controls.target.copy(focus);
    }
  }
  function paint(position,opts={}){
    pose=position;options=opts;
    const eye=mode==='eye',hit=opts.cloud?null:opts.hit;
    key.position.z=30-pose.s;key.target.position.z=-120-pose.s;
    zone.visible=!opts.cloud;
    move(pose,cfg.height,hit,!eye);
    for(let i=0;i<lenses.length;i++)lenses[i](opts.rig?.[i],!!opts.cone,eye);
    cloud(opts.cloud,opts.points);
    mark.visible=!!hit?.point;
    if(mark.visible){
      const [x,y,s]=hit.point;mark.position.set(x,y,-s);
    }
    follow();render();
  }
  function angle(next){
    mode=next;
    controls.enabled=mode!=='eye'&&mode!=='follow';
    camera=mode==='side'||mode==='front'?section:perspective;
    controls.object=camera;
    camera.zoom=1;
    perspective.fov=mode==='eye'?66:mode==='follow'?55:33;
    camera.updateProjectionMatrix();
    if(controls.enabled){
      const origin={iso:[-345,158,-311],side:[-420,0,0],front:[0,0,-325]}[mode];
      camera.position.set(...origin).add(controls.target);
      controls.update();
    }
    if(pose)paint(pose,options);
  }
  function resize(){
    const w=canvas.clientWidth,h=canvas.clientHeight;
    if(!w||!h||disposed)return;
    renderer.setSize(w,h,false);
    perspective.aspect=w/h;perspective.updateProjectionMatrix();
    const f=Math.max(134,211*h/w);
    Object.assign(section,{left:-f*w/h,right:f*w/h,top:f,bottom:-f});
    section.updateProjectionMatrix();render();
  }
  function setScene(config,objects){
    if(!room||cfg.length!==config.length){
      if(room)release(room);
      room=studio(config.length);scene.add(room);
    }
    cfg=config;
    // Reuse meshes and map while the editor drags or resizes obstacles.
    while(blocks.length<objects.length)blocks.push(obstacle(zone,map));
    blocks.forEach((block,i)=>block.place(objects[i]));
  }
  function pick(clientX,clientY){
    if(!zone.visible||!pose||disposed)return null;
    const rect=canvas.getBoundingClientRect();
    if(!rect.width||!rect.height)return null;
    const x=2*(clientX-rect.left)/rect.width-1,y=1-2*(clientY-rect.top)/rect.height;
    if(Math.abs(x)>1||Math.abs(y)>1)return null;
    const picker=new T.Raycaster();
    picker.setFromCamera({x,y},camera);
    let chosen=null,nearest=Infinity;
    for(const block of blocks){
      const id=block.pick(picker.ray,at);
      if(id===null)continue;
      const d=picker.ray.origin.distanceTo(at);
      if(d>=camera.near&&d<nearest){chosen=id;nearest=d}
    }
    return chosen;
  }
  function dispose(){
    if(disposed)return;
    disposed=true;observer.disconnect();
    controls.removeEventListener('change',render);controls.dispose();
    key.shadow.dispose();
    if(!blocks.length)map.dispose();
    release(scene);renderer.dispose();
  }
  const observer=new ResizeObserver(resize);
  observer.observe(canvas);
  controls.addEventListener('change',render);
  resize();angle('iso');
  return {paint,setScene,angle,pick,dispose};
}
