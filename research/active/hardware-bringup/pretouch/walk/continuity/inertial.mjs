// Headband and chest IMUs. Centimetres, seconds, no absolute origin sensor.
// The short-walk estimator consumes only the two calibrated sample streams.
import {neckRig,hardware} from '../filament/neck-rig.mjs';
import {neckReader} from '../filament/neck.mjs';

const profiles=Object.freeze({room:'normal',hard:'stress',ideal:'ideal'});
const clip=x=>Math.max(-13,Math.min(13,x));
const abs=Math.abs;

// Fit a bounded displacement to a relative velocity excursion. A symmetric
// difference rejects constant/linear velocity drift. Longer apertures also
// admit more chest swing, so require prominence per unit time, not a fixed
// speed threshold. The left and right shoulders must BOTH be present.
function motion({preview=true,initial=true}){
  const position=new Float64Array(64),velocity=new Float64Array(64),angles=new Float64Array(64);
  let k=-1,event=-Infinity,origin=0,best=0,displacement=0;
  let onset=-Infinity,jump=0,slow=0,smooth=0;
  return sample=>{
    k++;
    const {angle}=sample,z=sample.raw-sample.lever;
    position[k&63]=z;
    angles[k&63]=angle;
    const current=velocity[k&63]=(z-position[(k-6)&63])*10;
    for(let r=7;r<=17;r++){
      const first=velocity[(k-2*r)&63],peak=velocity[(k-r)&63];
      const a=peak-first,b=peak-current;
      if(a*b<=0)continue;
      const strength=Math.min(abs(a),abs(b))/r;
      if(strength<=1.6)continue;
      if(k-event>=30){origin=displacement;best=0;event=k}
      if(strength<=best)continue;
      const delta=(a+b)*.5*(.25+.8*(r-8)/60);
      const arc=angle-angles[(k-2*r-15)&63];
      let x=clip(origin+delta);
      // The open integral is trustworthy for only a short startup interval.
      if(initial&&k<90&&origin===0&&x*z>0&&abs(x-z)<4)x=.6*x+.4*z;
      // Side tilt is a weak cue; a counter-tilt must not reverse a pulse.
      if(arc*delta>0&&abs(arc)>.45*abs(delta)&&abs(angle-x)<4)x=.65*x+.35*angle;
      displacement=clip(x);
      best=strength;
    }

    // A short, reversible preview from the leading slope. Never integrate
    // previews or let the braking slope create a second event.
    const fresh=k-event>=30;
    if(k-onset>25)jump=0;
    const change=current-velocity[(k-8)&63];
    if(preview&&fresh&&abs(change)>=17&&abs(change)>abs(jump)&&jump*change>=0){
      if(!jump)onset=k;
      jump=change;
    }
    const provisional=fresh&&k-onset<=16;
    const rate=10*(angle-angles[(k-6)&63]);
    let cm=displacement;
    if(preview&&fresh&&abs(rate)>25&&abs(z)>.35&&change*rate>0)cm=angle;
    if(provisional)cm=displacement+.21*jump;

    // Before the first confirmed change, allow a slow slide to leave an
    // estimate only if both a smoothed shift and tilt have been observed.
    // Tilt need not have the same sign. This cannot discover a static offset.
    smooth+=.1*(z-smooth);
    if(initial&&event===-Infinity){
      const early=k<90&&abs(angle)>1;
      if(early&&abs(smooth)>3.5)slow=clip(1.2*smooth);
      if(!provisional){
        if(slow)cm=slow;
        else if(early&&abs(z)>2.4)cm=z;
        else if(abs(angle)>4.5&&angle*z>0&&abs(z)>1)cm=angle;
      }
    }
    return {cm:clip(cm),provisional};
  };
}

function profile(condition){
  if(!Object.hasOwn(profiles,condition))throw Error('Unknown inertial condition');
  return profiles[condition];
}

// Callback contract is identical to neckReader: paired 100 Hz raw IMUs
// [ax,ay,as,wx,wy,ws] in g and rad/s, k=-100..-1 stationary warmup.
// 'ideal' here sets ONLY the internal processing cadence (60 Hz). The
// synthetic noise is in the supplied raw data. The OUTER release clock
// applies the original sparse reporting, delay and 8 ms sample latency.
export function inertialReader({head,chest},condition='room',options={}){
  const {hz,delay}=hardware[profile(condition)];
  const checked=read=>k=>{
    const z=read(k);
    if(z?.length!==6||!z.every(Number.isFinite))throw Error('Invalid six-axis sample');
    return z;
  };
  const raw=neckReader({head:checked(head),chest:checked(chest)},'ideal');
  const step=motion(options);
  let prev=-Infinity,k=-1,result={cm:0,ok:false,index:-1,fused:0,provisional:false};
  return now=>{
    if(!Number.isFinite(now)||now<0||now<prev)throw Error('Bad inertial clock');
    prev=now;
    const end=Math.floor((now-delay)*hz+1e-8)*(60/hz);
    while(k<end){
      const sample=raw(++k/60);
      const {index,fused}=sample;
      result={...step(sample),index,fused,ok:index>=0};
    }
    return {...result};
  };
}

export function inertial(poses,seed,{unit,condition='room'}={}){
  const rig=neckRig(poses,seed,{unit,name:profile(condition)});
  const read=inertialReader(rig,condition);
  const cm=[],ok=[];
  for(const {t} of poses){
    const x=read(t);
    cm.push(x.cm);ok.push(x.ok);
  }
  return {cm,ok};
}
