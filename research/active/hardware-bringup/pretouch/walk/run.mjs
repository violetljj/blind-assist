import {courses,collide,demoTarget,step} from './course.mjs';

export const VERSION='pretouch-walk-2';
export const defaults=Object.freeze({
  height:176,speed:110,mount:'chest',res:8,pitch:6,fov:45,delay:100,hold:850,
  noise:true,seed:17,length:1200,physics:true,ambient:12,exposure:15,power:100
});
export const limits={
  height:[150,195],speed:[50,180],pitch:[-20,30],fov:[30,95],delay:[0,500],
  hold:[0,1800],ambient:[0,100],exposure:[2,40],power:[10,200],
  seed:[0,2147483647],length:[1200,1200]
};
export const sizes={
  x:[-140,140],y:[80,210],s:[120,1100],w:[2,280],h:[1,120],d:[2,220],rho:[.01,.95,.01]
};
export const origin=()=>({t:0,s:0,x:0,lean:0,duck:0});

function check(condition,message){
  if(!condition)throw Error(message);
}
const record=o=>o!==null&&typeof o==='object'&&!Array.isArray(o);

function readConfig(input){
  check(record(input),'缺少设备配置');
  const c={};
  for(const key of Object.keys(defaults)){
    check(Object.hasOwn(input,key),'缺少配置 '+key);
    c[key]=input[key];
  }
  for(const [key,[min,max]] of Object.entries(limits)){
    check(Number.isInteger(c[key])&&c[key]>=min&&c[key]<=max,'配置越界 '+key);
  }
  check(['head','chest','dual'].includes(c.mount),'无效的安装位置');
  check(typeof c.noise==='boolean'&&typeof c.physics==='boolean','无效的传感器开关');
  check([8,24,48].includes(c.res)&&(!c.physics||c.res===8),'无效的传感器分辨率');
  return c;
}

function readObjects(input){
  check(Array.isArray(input)&&input.length<=20,'场景须包含 0 至 20 件障碍');
  const ids=new Set(),objects=[];
  for(const source of input){
    check(record(source),'障碍格式错误');
    const {id,name}=source;
    check(typeof id==='string'&&/^[a-zA-Z0-9_-]+$/.test(id)&&!ids.has(id),'障碍编号无效或重复');
    ids.add(id);
    check(typeof name==='string'&&name.trim()&&name.length<=40,'障碍名称须为 1 至 40 个字符');
    const box={id,name};
    for(const [k,[min,max]] of Object.entries(sizes)){
      const value=(k==='rho'&&!Object.hasOwn(source,k)) ? .5 : source[k];
      check((k==='rho'?Number.isFinite(value):Number.isInteger(value))&&value>=min&&value<=max,
        '障碍 '+id+' 的参数越界 '+k);
      box[k]=value;
    }
    objects.push(box);
  }
  return objects;
}

// Only inputs cross this boundary. Results, sensor frames and UI fields are
// deliberately discarded; the same stepping rules are used for live and replay.
export function validateRun(data){
  check(record(data)&&data.version===VERSION,'回放版本不匹配');
  const cfg=readConfig(data.cfg),objects=readObjects(data.objects);
  const max=1+Math.ceil(cfg.length*60/cfg.speed);
  check(Array.isArray(data.poses)&&data.poses.length>=1&&data.poses.length<=max,'轨迹帧数错误');
  const poses=[];
  for(const raw of data.poses){
    check(record(raw),'轨迹帧格式错误');
    const prev=poses.at(-1);
    check(!prev||prev.s<cfg.length,'终点后仍有轨迹');
    for(const key of ['t','s','x','lean','duck'])check(Number.isFinite(raw[key]),'轨迹缺少数值 '+key);
    const expected=prev?step(prev,raw,cfg):origin();
    for(const key of Object.keys(expected)){
      check(Math.abs(raw[key]-expected[key])<1e-7,'第 '+(poses.length+1)+' 帧违反运动约束 '+key);
    }
    poses.push(expected);
  }
  return {version:VERSION,cfg,objects,poses};
}

// Both edges receive the same motion, irrespective of the hidden rear surface.
// Begin returning 45 cm past each front edge and aim to finish by +90 cm.
const fronts=courses[1].objects.map(o=>o.s-o.d/2);
function returnTarget(s){
  for(const front of fronts){
    const offset=s-front;
    if(offset>=-130&&offset<=90){
      return {lean:-12*Math.min(1,(offset+130)/90,(90-offset)/45)};
    }
  }
  return {lean:0};
}

export function reference(cfg,demo=false){
  check(cfg.length>0&&cfg.length<=1200&&cfg.speed>=50&&cfg.speed<=180,'无效的路长或速度');
  const poses=[origin()];
  const target=demo==='return'?returnTarget:demo?demoTarget:origin;
  while(poses.at(-1).s<cfg.length){
    const last=poses.at(-1);
    poses.push(step(last,target(last.s),cfg));
  }
  return poses;
}

const contactKey=h=>h.id+':'+h.part;
export function logPath(cfg,objects){
  const events=[];
  let last=null,active=new Set();
  function add(pose){
    const hits=collide(cfg,objects,last??pose,pose);
    const fresh=hits.filter(h=>!active.has(contactKey(h)));
    events.push(...fresh);
    // A swept hit can both start and end within one tick. Carry over only
    // contacts still present at the endpoint; later re-entry is a new event.
    active.clear();
    if(hits.length)for(const h of collide(cfg,objects,pose,pose))active.add(contactKey(h));
    last={...pose};
    return fresh;
  }
  return {events,add};
}
