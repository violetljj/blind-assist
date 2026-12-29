import {scenes} from '../triad/scenes.mjs';
import {createFeedback} from '../sense.mjs';
import {temporal} from '../triad/temporal.mjs';
import {fresh} from './fresh.mjs';
import {points,controls} from './points.mjs';
import {observe,score,prefix} from './harness.mjs';
import {patch} from './patch.mjs';
import {volume} from './volume.mjs';
import {contour} from './contour.mjs';

export const types=['patch','volume','contour','vote'];
export const variants={patch:'centers',volume:'flat',contour:'raw'};

export function* tasks(stage){
  if(stage!=='dev'&&stage!=='check')throw Error('stage must be dev or check');
  for(const scene of stage==='dev'?scenes:fresh){
    const old=scene.split==='tune'?[29,73]:[113,307];
    for(const error of stage==='dev'?[0]:[0,-2,2])
      for(const ambient of [4,65])for(const rho of [.04,.18,.60])
        for(const seed of stage==='dev'?old:[911,1277,1913,2617])
          yield {stage,id:scene.id,error,ambient,rho,seed};
  }
}

// A consensus request needs two *current* supporting scores, with contacts
// no more than 12 cm apart in longitudinal position. Never blend coordinates.
export function agree(outputs){
  let best=null,level=0;
  for(let i=0;i<outputs.length;i++)for(let j=i+1;j<outputs.length;j++){
    const a=outputs[i],b=outputs[j];
    if(!a.source||!b.source||Math.abs(a.source[2]-b.source[2])>12)continue;
    const x=Math.max(a.left,a.right),y=Math.max(b.left,b.right);
    if(Math.min(x,y)>level){level=Math.min(x,y);best=x<=y?a:b}
  }
  return best??{left:0,right:0,part:null,source:null,captured:null};
}

export function policies(chosen=null){
  const methods={
    memory:c=>createFeedback(c,false),
    refine:c=>temporal(c,'refine'),
    patch:c=>patch(c),centers:c=>patch(c,'points'),
    volume:c=>volume(c),flat:c=>volume(c,'flat'),
    contour:c=>contour(c),raw:c=>contour(c,'raw'),
    vote:c=>{
      const voters=[patch(c),volume(c),contour(c)];
      return (p,f)=>agree(voters.map(v=>v(p,f)));
    }
  };
  for(const [i,param] of controls.entries()){
    if(chosen===null||chosen==='p'+i)methods['p'+i]=c=>points(c,param);
  }
  if(chosen!==null&&!(chosen in methods))throw Error('Bad point control');
  return methods;
}
export const stream=u=>observe((u.stage==='dev'?scenes:fresh)[u.id],u);
export function evaluate(u,chosen=null,trace=null){
  const obs=stream(u),rows=score(obs,policies(chosen),trace);
  const hash=prefix(obs,(u.stage==='dev'?scenes:fresh)[u.id&~1]);
  return rows.map(r=>({...r,prefix:hash}));
}
export function solve({unit,chosen}){
  return evaluate(unit,chosen).map(r=>JSON.stringify(r)+'\n').join('');
}
