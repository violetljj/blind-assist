// Pairs share the complete motion, materials, nuisance field and photon seed.
// Only the target moves. cm, seconds, degrees.
import {prepare} from '../engine.mjs';
import {logPath} from '../run.mjs';
import {randomPairs} from '../sweep/random.mjs';
import {random,kinds} from './gait.mjs';
import {wires} from './wires.mjs';

export const batches={
  pilot:[761951,288,192,144,96],
  main:[2305973,1152,1152,576,384],
};
const int=(r,l,h)=>l+Math.floor(r()*(h-l+1));
const sign=r=>r()<.5?-1:1;
const choose=(r,v)=>v[Math.floor(r()*v.length)];
const shape=(id,x,y,s,w,h,d,rho)=>({id,name:id,x,y,s,w,h,d,rho});
const copy=x=>structuredClone(x);
function valid(spec){
  const {cfg,objects,poses}=prepare(spec);
  const judge=logPath(cfg,objects);
  for(const p of poses){
    if(p.s>400)break;
    judge.add(p);
  }
  return judge.events;
}
function check(a,b){
  const hits=valid(a);
  return hits.length&&hits[0].id==='target'&&hits[0].part==='head'&&
    hits.every(e=>e.id==='target')&&!valid(b).length;
}
function rod(i,r){
  const h=i%4+1,rho=[.02,.05,.08,.12][(i>>2)%4];
  const ambient=[0,10,40][Math.floor(i/16)%3],band=Math.floor(i/48)%3;
  const behind=Math.floor(i/144)%2===1;
  const family=behind?'杆与亮背板':'独立细杆';
  for(let k=0;k<80;k++){
    const speed=[83,118,151][band]+int(r,-5,5),height=int(r,154,191);
    const side=sign(r),lean=choose(r,[0,0,0,int(r,-7,7)]),duck=int(r,0,9),x=int(r,-14,14);
    const y=height-duck-int(r,7,19),s=int(r,196,313),w=2*int(r,14,51);
    const near=r()<.5?int(r,5,9):int(r,-11,4);
    const gap=r()<.5?int(r,1,5):int(r,6,23);
    const post=shape('target',x+lean+side*(w/2+near),y,s,w,h,2*int(r,1,4),rho);
    const scene=[post];
    if(behind){
      const up=height-duck+int(r,1,7);
      scene.push(shape('back',x+lean,up+10,s+int(r,34,99),158,20,6,.84));
    }
    const a={scene,cfg:{speed,height},motion:[{s:int(r,12,49),x,lean,duck}]};
    const b=copy(a);
    b.scene[0].x=x+lean+side*(w/2+10+gap);
    if(check(a,b))return {pair:[a,b],ambient,family};
  }
  throw Error('No matched rod '+i);
}
function edge(i,r){
  // Motion can start after the early deadline. No sensor can see the future.
  for(let k=0;k<100;k++){
    const speed=int(r,85,151),height=int(r,156,189),s=int(r,212,323);
    const side=sign(r),x=int(r,-17,17),duck=int(r,0,8);
    const lean=side*int(r,4,10)*(i%4===3?-1:1);
    const x0=x+lean,w=2*int(r,4,29);
    const hit=shape('target',x0+side*(w/2+int(r,4,9)),height-duck-int(r,9,16),
      s,w,int(r,5,14),2*int(r,1,6),choose(r,[.16,.25,.52,.77]));
    const order=i%4,when=order===0?int(r,25,54):order===1?int(r,78,117):
      order===2?s-Math.round(speed*.66):int(r,40,74);
    const motion=[{s:15,x,duck},{s:when,lean}];
    const a={scene:[hit],cfg:{height,speed},motion},b=copy(a);
    b.scene[0].x=x0+side*(w/2+int(r,11,17));
    if(check(a,b))return {pair:[a,b],ambient:choose(r,[2,16,40]),
      family:['早偏向','中途偏向','临近才偏','反向避开边缘'][order]};
  }
  throw Error('No matched edge '+i);
}

function quiet(i,r){
  const height=int(r,157,190),speed=int(r,80,151),s=int(r,197,311),side=sign(r),k=i%4;
  const scene=[[],[shape('top',0,height+12,s,176,12,10,.81)],
    [shape('side',side*57,height-29,s,32,58,111,.61)],
    [shape('left',-58,height-11,s,54,16,6,.5),shape('right',58,height-11,s,54,16,6,.5)]][k];
  const spec={scene,cfg:{height,speed},motion:'straight'};
  if(valid(spec).length)throw Error('Blind control hit');
  return {pair:[spec],ambient:choose(r,[0,10,40]),family:['空场','高过头','侧墙','双侧净空'][k]};
}

export function cases(batch,groups=['rod','mix','edge','quiet']){
  if(groups.includes('wire')){
    if(batch!=='main'||groups.length!==1)throw Error('Wires are a separate control');
    return wires();
  }
  const plan=batches[batch];
  if(!plan)throw Error('Bad batch');
  const [seed,n,m,k,q]=plan;
  const out=[],modes=['static','walk','walk','rough'];
  let id=0;
  for(const [j,[key,count]] of [['rod',n],['mix',m],['edge',k],['quiet',q]].entries()){
    if(!groups.includes(key)){id+=count;continue}
    const r=random(seed+j*11711),rng=random(seed+98277+4567*j),mix=key==='mix'?randomPairs(m,seed+8149):null;
    const kindsAt=[],motions=[];
    const shuffled=a=>{
      const v=a.slice();
      for(let a=v.length-1;a>0;a--){const b=int(rng,0,a);[v[a],v[b]]=[v[b],v[a]]}
      return v;
    };
    for(let i=0;i<count;i++,id++){
      if(!(i%16)){
        kindsAt.push(...shuffled([...modes,...modes,...modes,...modes]));
        motions.push(...shuffled([...kinds,...kinds,...kinds,...kinds]));
      }
      const {pair,family,ambient}=mix?{pair:mix.slice(2*i,2*i+2).map(v=>v.spec),
        family:mix[2*i].family,ambient:choose(r,[0,10,40])}:({rod,edge,quiet})[key](i,r);
      const kind=kindsAt[i],unit={kind,gait:motions[i],ambient,offset:kind==='static'?0:
        int(rng,-2500,2500)/1000,seed:int(rng,1,2**30),wearSeed:int(rng,1,2**30),
        moveSeed:int(rng,1,2**30),auxSeed:int(rng,1,2**30)};
      out.push({id,unit,scenes:pair.map((spec,side)=>({id:2*id+side,group:key,family,
        positive:key!=='quiet'&&side===0,spec}))});
    }
  }
  return out;
}
