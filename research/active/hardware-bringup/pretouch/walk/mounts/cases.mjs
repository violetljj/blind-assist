// Conditions fixed before the comparative run. World units cm, seconds.
import {prepare} from '../engine.mjs';
import {logPath} from '../run.mjs';
import {rig} from '../sense.mjs';

export const pitches=[-6,-3,0,3,6,9,12,15,18,21];
export const albedos=[.02,.05,.17,.50,.88];
export const backgrounds=[0,4,12,40,100];
export const seeds=[17,23,47,71,101,139,191,233,307,401];
export const layouts=['chest','pair','dual'];
export function station(cfg,pose){
  if(cfg.mount!=='pair')return rig(cfg,pose);
  const [c]=rig({...cfg,mount:'chest'},pose);
  return [{...c,x:c.x-3},{...c,x:c.x+3}];
}
// Front plane at S=250. X/Y below denote the centre, or use a signed
// inner edge and a fixed 110 cm width for protrusions from the sides.
function box(x,y,w,h,d){return {x,y,s:250+d/2,w,h,d}}
const tip=(x,y,h,d)=>box(x+Math.sign(x)*55,y,110,h,d);
const back=[{s:95,lean:-12},{s:295,lean:0}];
const still='straight';
export const families=[
  // title, speed, positive obstacle, negative obstacle, positive/negative motion
  ['横跨细杆',110,box(0,164,240,2,4),box(0,182,240,2,4)],
  ['右侧头杆',110,tip(5,164,10,12),tip(15,164,10,12)],
  ['左上细枝',90,tip(-7,169,4,6),tip(-12,169,4,6)],
  ['低梁下缘',140,box(0,178,248,12,44),box(0,186,248,12,44)],
  ['窄吊牌',120,box(-7,185,6,60,6),box(-21,185,6,60,6)],
  ['右肩凸箱',110,tip(20,139,10,24),tip(31,139,10,24)],
  ['左肩擦边',90,tip(-24,137,16,20),tip(-28,137,16,20)],
  ['右侧垂板',140,tip(18,171,54,12),tip(35,171,54,12)],
  ['檐下回正',110,tip(5,163,12,96),tip(5,163,12,16),back,back],
  ['临近偏头',110,tip(14,163,8,12),tip(14,163,8,12),[{s:160,lean:9}],still]
];
export const scenes=families.flatMap(([name,speed,a,b,p=still,n=still],k)=>
  [a,b].map((o,j)=>({id:k*2+j,positive:!j,name,speed,motion:j?n:p,
    scene:[{id:'o1',name,...o}]})));
export function trial(i){
  const c=scenes[i];
  const run=prepare({scene:c.scene,motion:c.motion,cfg:{speed:c.speed}});
  // Every condition has cleared the last possible target at this point.
  run.poses=run.poses.filter(p=>p.s<=400+1e-8);
  const ledger=logPath(run.cfg,run.objects);
  for(const p of run.poses)ledger.add(p);
  const hit=ledger.events[0]??null;
  if(!!hit!==c.positive)throw Error('Unexpected contact class '+i);
  return {run,hit,stop:hit?.t??run.poses.at(-1).t};
}
export function* groups(){
  for(const ambient of backgrounds)for(const seed of seeds)
    for(let i=0;i<scenes.length;i++)yield {ambient,seed,i};
}
