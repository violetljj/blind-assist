// Optional gate on the same raw main-return signal. Neither background
// subtraction nor conversion from a specific device is assumed here.
import {thin} from './thin.mjs';

function strongEnough(frame,request){
  const v=frame.views[0];
  const [x,y,s]=request.source;
  const step=2*Math.tan(v.fov*Math.PI/360)/8;
  let level=0,peak=0,i=0;
  for(let k=0;k<64;k++)if(v.depth[k]>0){
    const point=frame.points[i++],signal=v.signal[k];
    if(!Number.isFinite(signal)||signal<0)throw Error('Invalid main signal');
    if(point===request.source)level=signal;
    if(Math.abs(point[2]-s)>9||Math.abs(point[0]-x)>40||
       Math.abs(point[1]-y)>Math.max(8,.9*v.depth[k]*step))continue;
    peak=Math.max(peak,signal);
  }
  return level>0&&level>=.8*peak;
}

// Use only after the main lane. Do not publish lower, pre-filter requests.
export function thinSignal(cfg){
  const edge=thin(cfg),delay=cfg.delay/1000;
  let latest=null,cached=null,pass=false;
  return (p,f,answer)=>{
    if(f&&f.t>(latest?.t??-Infinity)+1e-8&&f.t<=p.t-delay+1e-8&&p.t-delay-f.t<=1/15+1e-8){
      if(f.views[0].signal?.length!==64)throw Error('Expected 64 main-return signals');
      latest=f;
      cached=null;
    }
    const request=edge(p,f,answer);
    if(request===answer)return answer;
    if(request!==cached){
      if(request.captured!==latest?.t)throw Error('Missing measured support');
      pass=strongEnough(latest,request);
      cached=request;
    }
    return pass?request:answer;
  };
}
