// Already-seen development motion fixtures only. No new ToF photons.
// Keep startup and missing observations in the denominator as zero offset.
import {fixtures} from './neck-bench.mjs';
import {images} from './marker-camera.mjs';
import {markerReceiver} from './marker.mjs';

const side=x=>Math.abs(x)<3?0:Math.sign(x);
function score(){
  let paths=0,n=0,valid=0,age=0,m=0,neutral=0,wrong=0,noAnchor=0,over5=0;
  const errors=[];
  return {
    add(out,poses,receiver){
      paths++;noAnchor+=receiver.anchor===null;
      for(const [i,r] of out.entries()){
        const target=poses[i].lean,delta=Math.abs(r.cm-target);
        n++;valid+=r.ok;age+=r.ok?r.age:0;
        errors.push(delta);m+=delta;neutral+=Math.abs(target);
        wrong+=side(r.cm)!==side(target);
        over5+=delta>5;
      }
    },
    finish(){
      errors.sort((a,b)=>a-b);
      return {paths,n,valid,noAnchor,meanAge:age/valid,neutral:neutral/n,
        mae:m/n,p90:errors[Math.floor(.9*(n-1))],wrong,over5};
    }
  };
}
export function markerStudy(seed=7917){
  if(!Number.isInteger(seed))throw Error('Expected integer route seed');
  const n=120,names=['ideal','normal','stress'];
  const groups={},losses={};
  for(const {poses,profile,key,mode,kind,name,type} of fixtures(n,seed,names)){
    const stats=losses[name]??={};
    const {zero,packets}=images(poses,key,profile,stats);
    for(const [method,options] of [['pair',{}],['mid',{useYaw:false}],['raw',{calibrate:false}]]){
      const sensor=markerReceiver(zero,options);
      let j=0;
      const out=poses.map(({t})=>{
        const f=packets[j];
        return sensor.tick(t,f&&f.arrival<=t+1e-8?packets[j++]:null);
      });
      const labels=[name+'/'+method];
      if(name==='normal'&&method==='pair')labels.push(mode,kind,type);
      for(const k of labels)(groups[k]??=score()).add(out,poses,sensor);
    }
  }
  const results=Object.fromEntries(Object.entries(groups).map(([k,g])=>[k,g.finish()]));
  return {n,seed,losses,results};
}
if(import.meta.main)console.log(JSON.stringify(markerStudy(Number(process.argv[2]??7917))));
