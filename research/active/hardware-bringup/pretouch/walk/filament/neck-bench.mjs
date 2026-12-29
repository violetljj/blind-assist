// IMU-only transport and observability fixtures. No optical acquisition.
import {step} from '../course.mjs';
import {gait,random,kinds} from './gait.mjs';
import {neckTrace} from './neck.mjs';

export function routes(i,seed){
  const key=(seed+Math.imul(i,2654435761))>>>0,r=random(key^0x36805c32);
  const signed=()=>r()<.5?1:-1;
  const x=signed()*24*r(),duck=r()<.5?0:13*r();
  const lean=signed()*(4+6*r());
  // Keep the same clock and motion draws as the shared development fixtures.
  r();r();
  const type=['neutral','early','late','return','reverse','slow'][i%6];
  const start=(type==='late'?1.3:0)+.08+.63*r(),change=2.05+.25*r();
  const speed=80+70*r(),cfg={speed,length:1000};
  const poses=[{x:0,duck:0,lean:0,t:0,s:0}];
  while(poses.length<241){
    const p=poses.at(-1),u=p.t-start,stop=p.t>=change;
    const first=type==='neutral'?0:type==='slow'?lean*Math.min(1,u/1.3):lean;
    const target=stop&&type==='return'?0:stop&&type==='reverse'?-.8*lean:first;
    const b=step(p,{x:p.t<.4?0:stop?-x:x,duck:p.t<.62||stop?0:duck,
      lean:u<0?0:target},cfg);
    poses.push(b);
  }
  return {poses,key,type,start,offset:4*r()-2};
}

export function* fixtures(n,seed,names=['normal'],modes=kinds,jitters=['static','walk','rough']){
  for(let i=0;i<n;i++){
    const {poses:original,key,type,start,offset}=routes(i,seed);
    for(const mode of modes){
      const poses=gait(original,key,mode);
      for(const name of names)for(const kind of jitters){
        const profile={name,unit:{kind,offset,wearSeed:key^0x7ed26fe9}};
        yield {poses,profile,key,type,start,mode,kind,name};
      }
    }
  }
}

const side=x=>Math.abs(x)<3?0:Math.sign(x);
const quantile=(arr,q)=>arr.length?arr[Math.floor(q*(arr.length-1))]:null;
function score(){
  let paths=0,n=0,wrong=0,over5=0,error=0,opposite=0,away=0,near=0,extra=0,rapid=0;
  const errors=[],delays=[];
  return {
    add(out,poses,type){
      paths++;
      for(let i=0;i<poses.length;i++){
        const truth=poses[i].lean,x=out[i],a=side(x),b=side(truth);
        if(!Number.isFinite(x))throw Error('Bad estimate');
        const e=Math.abs(x-truth);
        n++;wrong+=a!==b;over5+=e>5;error+=e;errors.push(e);
        if(b){away++;opposite+=a===-b}
        else{near++;extra+=a!==0}
      }
      if(type==='early'||type==='late'){
        const j=poses.findIndex(p=>side(p.lean));
        if(j<0||j+32>=poses.length)throw Error('Short motion');
        const b=side(poses[j].lean);
        rapid++;
        for(let i=j;i<=j+30;i++){
          if([0,1,2].every(k=>side(out[i+k])===b)){
            delays.push((i-j)/60);break;
          }
        }
      }
    },
    summary(){
      errors.sort((a,b)=>a-b);delays.sort((a,b)=>a-b);
      return {paths,n,mae:error/n,p90:quantile(errors,.9),wrong,over5,opposite,away,near,extra,
        rapid,reported:delays.length,lagMedian:quantile(delays,.5),lag90:quantile(delays,.9)};
    }
  };
}

export function neckStudy(seed=7917){
  if(!Number.isInteger(seed))throw Error('Expected integer seed');
  const n=120,names=['ideal','normal','stress'];
  const groups={};
  for(const {poses,profile,key,mode,kind,name,type} of fixtures(n,seed,names)){
    const {angle,delta,open,drift,fused}=neckTrace(poses,key,profile);
    const alt=neckTrace(poses,key,{...profile,calibrated:true});
    const zero=new Array(poses.length).fill(0);
    for(const [method,value] of Object.entries({zero,angle,open,drift,delta,fused,
        calOpen:alt.open,calDelta:alt.delta})){
      const rows=[name+'/'+method];
      if(name==='normal'&&['angle','delta','fused'].includes(method))
        for(const label of [kind,mode,type])rows.push(label+'/'+method);
      for(const row of rows)(groups[row]??=score()).add(value,poses,type);
    }
  }
  return {seed,n,results:Object.fromEntries(Object.entries(groups).map(([k,v])=>[k,v.summary()]))};
}

if(import.meta.main)console.log(JSON.stringify(neckStudy(Number(process.argv[2]??7917))));
