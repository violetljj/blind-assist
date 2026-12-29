import {createFeedback} from '../sense.mjs';

// Centimetres, degrees. Eye index follows the physical side, even when the
// pitches are exchanged: do not also swap the detector's noise stream.
export function makeRig(cfg,pose){
  const {res,pitch,mount,split=0}=cfg;
  const top=cfg.height-pose.duck;
  const lens=(dx,down,advance,angle)=>({
    x:pose.x+dx,y:top-down,s:pose.s+advance,pitch:angle,
    fov:45,vfov:45,cols:res,rows:res
  });
  if(mount==='chest')return [lens(0,41,16,pitch)];
  if(mount==='pair')return [lens(-3,41,16,pitch+split),lens(3,41,16,pitch-split)];
  if(mount==='dual')return [lens(-17,39,13,pitch+split),lens(17,39,13,pitch-split)];
  throw RangeError('Unknown triad mount: '+mount);
}

const MEMORY=.4, SCOUT=1, VERIFY=1.25, FALLBACK=.65; // seconds
const FRONT=13, DS=8, EPS=1e-8; // nominal front of body, S tolerance (cm)

// Index old scout returns by world S, not a pixel index shared between
// cameras. Only compare overlapping X/Y footprints in neighbouring slices.
function matches(history,p,half){
  const slice=Math.floor(p[2]/DS);
  for(let i=history.length-1;i>=0;i--){
    const bins=history[i].bins;
    for(let j=slice-1;j<=slice+1;j++){
      const bucket=bins.get(j);
      if(!bucket)continue;
      for(const hit of bucket){
        const q=hit.p,span=half+hit.half;
        if(Math.abs(p[2]-q[2])<=DS && Math.abs(p[0]-q[0])<=span &&
           Math.abs(p[1]-q[1])<=span)return true;
      }
    }
  }
  return false;
}

// The apparent elevation of a fixed overhead target rises on approach.
// Lower-pitched eye scouts first; higher-pitched eye verifies later. Neither
// the warning score nor the ordinary hold/latency model changes.
export function division(cfg){
  const feedback=createFeedback(cfg,false);
  if(cfg.mount==='chest'||!cfg.split)return feedback;
  const scout=cfg.split>0?1:0,history=[];
  const scale=Math.tan(Math.PI/8)/cfg.res;
  const far=FRONT+cfg.speed*SCOUT,near=FRONT+cfg.speed*VERIFY;
  const fallback=FRONT+cfg.speed*FALLBACK;
  let last=-Infinity;
  return (pose,frame)=>{
    if(!frame||frame.t<=last||frame.t>pose.t+EPS)return feedback(pose,null);
    last=frame.t;
    while(history.length&&history[0].t<last-MEMORY-EPS)history.shift();
    const bins=new Map(),points=[];
    let k=0;
    // createToF/createArray flatten valid cells in camera and raster order.
    // Keep the measured point and its capture time; never average two surfaces.
    for(let eye=0;eye<2;eye++){
      const {depth}=frame.views[eye];
      for(let z=0;z<depth.length;z++){
        if(!(depth[z]>0))continue;
        const p=frame.points[k++],d=p[2]-pose.s;
        if(d<=fallback){
          points.push(p); // late, unconfirmed fallback from either eye
        }else if(eye===scout){
          if(d<far)continue;
          const key=Math.floor(p[2]/DS);
          let bucket=bins.get(key);
          if(!bucket)bins.set(key,bucket=[]);
          bucket.push({p,half:depth[z]*scale});
        }else if(d<=near&&matches(history,p,depth[z]*scale)){
          points.push(p);
        }
      }
    }
    // Do not let a simultaneous detection in the other eye count as history.
    if(bins.size)history.push({t:last,bins});
    return feedback(pose,{t:last,points});
  };
}
