// Development fixtures only. Fixed clocks, no forward ToF data or task labels.
import {routes} from '../filament/neck-bench.mjs';
import {gait,kinds} from '../filament/gait.mjs';
import {silhouette} from './silhouette.mjs';

const profiles={room:{},hard:{condition:'hard'},flip:{condition:'flip'},rail:{railX:2}};

function fixture(i,turn){
  const {key,poses,offset,type}=routes(i,turn?300422:742869);
  const unit={kind:turn?'static':'walk',wearSeed:key^0x236021,offset:4+offset};
  const track=turn?poses.map(({t})=>({t,x:0,duck:0,lean:0,pitch:0,roll:0,
    yaw:35*(i%2?-1:1)*Math.sin(t*Math.PI/2)})):gait(poses,key,kinds[Math.floor(i/6)]);
  return {key,unit,track,type:turn?'turn':type};
}
export function bench(){
  const output={};
  for(const mode of ['turn','motion']){
    const group=output[mode]={};
    for(const [name,options] of Object.entries(profiles)){
      const rows=[];
      for(let i=0;i<24;i++){
        const {track,unit,key,type}=fixture(i,mode==='turn');
        const {cm,ok}=silhouette(track,key,{unit,...options});
        let total=0,off=0,live=0,observed=0,opposite=0;
        for(const [j,p] of track.entries()){
          const error=Math.abs(p.lean-cm[j]);
          total+=error;
          off+=+(error>3);
          if(ok[j]){live++;observed+=error}
          if(Math.abs(cm[j])>=3&&Math.abs(p.lean)>=3&&cm[j]*p.lean<0)opposite++;
        }
        rows.push({key,type,n:track.length,total,off,live,observed,opposite});
      }
      const sum=k=>rows.reduce((s,r)=>s+r[k],0),n=sum('n'),live=sum('live');
      group[name]={n,live,mae:sum('total')/n,liveMae:live?sum('observed')/live:null,
        off:sum('off'),opposite:sum('opposite'),rows};
    }
  }
  return output;
}
if(import.meta.main)console.log(JSON.stringify(bench()));
