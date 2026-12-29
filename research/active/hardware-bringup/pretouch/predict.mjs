// No scene, raycaster, future pose, obstacle bounds or collision oracle in this API.
import {body} from './model.mjs';

export const HORIZON=1.6; // seconds; illustrative trigger horizon
export const PAD=1;       // cm; common sampling tolerance
export function policy(key,{height,speed,hold}){
  const history=[];
  return function receive({time,points,pose},now) {
    if(key==='C' && !Number.isFinite(pose))throw Error('C requires a pose channel');
    history.push({time,points});
    // hold = additional retention beyond the newest received frame.
    while(history[0].time<time-hold/1000-1e-8)history.shift();
    const parts=key==='A' ? null : body(height,key==='C'?pose:0);
    let ttc=Infinity,part=null,from=null;
    for(const frame of history){
      const advance=(now-frame.time)*speed;
      for(const p of frame.points){
        const z=p.d-advance;
        if(z>speed*HORIZON+15 || z< -15)continue;
        if(!parts) {
          if(Math.abs(p.x)>26+PAD || p.y>height+PAD || p.y<height-80-PAD)continue;
          const t=Math.max(0,(z-13-PAD)/speed);
          if(z>=-13-PAD && t<ttc){ ttc=t;part='box';from=frame.time }
        }else{
          for(const shape of parts){
            const {id,p:center,r}=shape;
            const cross=1-((p.x-center[0])/(r[0]+PAD))**2-((p.y-center[1])/(r[1]+PAD))**2;
            if(cross<0)continue;
            const front=(r[2]+PAD)*Math.sqrt(cross);
            if(z < -front) continue;
            const t=Math.max(0,(z-front)/speed);
            if(t<ttc){ttc=t;part=id;from=frame.time}
          }
        }
      }
    }
    return ttc<=HORIZON ? {alarm:true,part,ttc,source:from} :
      {alarm:false,part:null,ttc:null,source:null};
  };
}
