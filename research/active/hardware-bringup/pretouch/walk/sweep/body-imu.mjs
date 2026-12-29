// Sensitivity experiment only. The simulator (not the estimator) has the
// piecewise-linear chest path. Neither optical rays nor contacts are changed.
import {course} from './stream.mjs';
import {inertialTrack,sampleIMU} from './imu.mjs';
import {shift} from './shift.mjs';
import {mountInputs} from './acquisition.mjs';

const RAD=Math.PI/180,G=980.665,EPS=1e-8;

// Each slope jump of the original interpolant is an acceleration impulse.
// Do not append a stop impulse at the end of a contact-truncated path.
function jumps(poses){
  const out=[];
  let vx=0,vy=0;
  for(let i=1;i<poses.length;i++){
    const a=poses[i-1],b=poses[i],dt=b.t-a.t;
    if(!(dt>0))throw RangeError('Expected increasing trajectory times');
    const x=(b.x-a.x)/dt,y=(a.duck-b.duck)/dt;
    if(Math.abs(x-vx)>EPS||Math.abs(y-vy)>EPS)out.push({t:a.t,x:x-vx,y:y-vy});
    vx=x;vy=y;
  }
  return out;
}

// The width argument exists for isolated sensitivity checks, not fitting.
export function bodySpecific(poses,track,width=.30){
  if(!Number.isFinite(width)||width<=0)throw RangeError('Expected positive smoothing width');
  const events=jumps(poses);
  if(!events.length)return track.ideal;
  return t=>{
    const z=track.ideal(t);
    let lo=0,hi=events.length;
    while(lo<hi){
      const mid=(lo+hi)>>>1;
      if(events[mid].t<t)lo=mid+1;
      else hi=mid;
    }
    let ax=0,ay=0;
    for(let i=lo-1;i>=0;i--){
      const e=events[i],age=t-e.t;
      if(age>=width)break;
      // Unit-area, one-sided raised cosine. No pre-echo during calibration.
      const weight=(1-Math.cos(2*Math.PI*age/width))/width;
      ax+=e.x*weight;ay+=e.y*weight;
    }
    if(!ax&&!ay)return z;
    // R^T [ax, ay, 0] in local g. Forward speed is constant; lean affects
    // the head only. Gravity and lens oscillation are already in track.ideal.
    const {pitch,roll,yaw}=track.at(t);
    const p=pitch*RAD,r=roll*RAD,w=yaw*RAD;
    const x=ax*Math.cos(w),s=ax*Math.sin(w);
    const up=ay*Math.cos(p)-s*Math.sin(p);
    z[0]+=(x*Math.cos(r)+up*Math.sin(r))/G;
    z[1]+=(up*Math.cos(r)-x*Math.sin(r))/G;
    z[2]+=(ay*Math.sin(p)+s*Math.cos(p))/G;
    return z;
  };
}

export function disturbed(scene,record){
  const {poses,cfg}=course(scene);
  const {unit:{wearSeed},frames,profile}=record;
  const track=inertialTrack(...mountInputs(record.unit,profile));
  const base=profile?.head?poses.map(p=>({...p,x:p.x+p.lean})):poses;
  const read=shift(sampleIMU(bodySpecific(base,track),wearSeed));
  const out=[];
  for(let i=0;i<poses.length;i+=4){
    const t=poses[i].t;
    if(!record.profile&&t+cfg.delay/1000>poses.at(-1).t+EPS)break;
    if(frames[i/4]?.raw?.t!==t)throw Error('Expected original continuous 15 Hz recording');
    out.push(read(t));
  }
  if(out.length!==frames.length)throw Error('Extra frames after trajectory cutoff');
  return out;
}
