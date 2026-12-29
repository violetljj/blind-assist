// Reference sensitivity only. Static white/gray boards covering the full FoV.
// Do not equate a fitted scalar return multiplier to a device specification.
import {createOptical} from '../sweep/optical.mjs';
const central=[27,28,35,36],corners=[0,7,56,63];
const cam={x:0,y:0,s:0,pitch:0,yaw:0,roll:0,t:0};
export function checkBoard({gain,ambient,d,rho=.17,exposure=5,n=130,seed=71113}){
  const board={x:0,y:0,s:d+2,w:500,h:500,d:4,rho};
  const sensor=createOptical({exposure,ambient,power:100*gain,sub:4,noise:true,seed},[board]);
  const observed=[[],[]];
  for(let i=0;i<n;i++){
    const {depth}=sensor(cam,i);
    for(const [k,indices] of [central,corners].entries()){
      for(const j of indices)if(depth[j]>0&&Math.abs(depth[j]-d)<=Math.max(4,d*.12))
        observed[k].push(depth[j]-d);
    }
  }
  return observed.map(v=>({
    hit:v.length,n:4*n,p:v.length/(4*n),rmse:v.length?Math.sqrt(v.reduce((s,x)=>s+x*x,0)/v.length):null
  }));
}
export function selectBoard(d,bright,white,whiteLight){
  const bisect=(low,high,fn)=>{
    for(let i=0;i<11;i++){
      const mid=(low+high)/2;
      if(fn(mid))high=mid;else low=mid;
    }
    return Math.round((low+high)*5000)/10000;
  };
  const gain=bisect(.01,1,g=>checkBoard({gain:g,ambient:0,d})[0].p>=.9);
  const ambient=bisect(0,200,b=>checkBoard({gain,ambient:b,d:bright})[0].p<=.9);
  return {gain,ambient,table:[[d,0,.17],[bright,ambient,.17],[white,0,.88],[whiteLight,ambient,.88]]
    .map(([d,ambient,rho])=>({d,ambient,rho,model:checkBoard({gain,ambient,d,rho,n:512,seed:251281}),
      previous:checkBoard({gain:1,ambient,d,rho,n:512,seed:251281})}))};
}
if(import.meta.main){
  console.log(JSON.stringify({near:selectBoard(80,50,190,90),far:selectBoard(140,85,360,125)}));
}
