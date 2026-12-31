// Online post-processing for the under-chin camera. Uncertain initial
// centering, optional bounded extrapolation and a separate headband IMU.
import {receiver} from './silhouette-reader.mjs';

const clip=(x,c=13)=>Math.max(-c,Math.min(c,x));
export function blend(zero){
  const {tick,anchor}=receiver(zero);
  const bias=anchor??0;
  // Use the rest frame to learn appearance; don't blindly subtract a
  // large displacement. Scale reflects the small mounting errors tested.
  const subtract=bias/(1+(bias/1.35)**4);
  let seen=-Infinity,previous=0,velocity=0,stable=false;
  return (now,packet,imu=null)=>{
    if(imu!==null&&(!Number.isFinite(imu)||Math.abs(imu)>13))throw Error('Invalid inertia');
    const {cm,age,ok}=tick(now,packet);
    const weight=ok?1:age===null?0:Math.max(0,(.50-age)/(.50-13/60));
    const absolute=clip(cm+bias*weight),limited=clip(cm+(bias-subtract)*weight);
    if(ok&&now-age>seen+1e-8){
      const dt=now-age-seen,d=(limited-previous)/dt;
      stable=dt<.16&&d*velocity>0&&Math.min(Math.abs(d),Math.abs(velocity))>10;
      velocity=dt<.16?clip(d,50):0;
      previous=limited;seen=now-age;
    }
    const ahead=stable&&ok?clip(limited+clip(velocity*Math.min(age,.085),2.5)):limited;
    // A headband is a separate cost. It can carry a transient outage,
    // not a guarantee of absolute offset. Do not read it for optical-only.
    const mixed=imu===null?null:clip((1-.65*weight)*imu+.65*limited);
    return {cm,absolute,limited,ahead,mixed,ok};
  };
}

export function blendReplay(bus,n,imu=null){
  const tick=blend(bus.zero),ok=[],channels={cm:[],absolute:[],limited:[],ahead:[],mixed:[]};
  let j=0;
  for(let i=0;i<n;i++){
    const now=i/60,p=bus.packets[j];
    const packet=p&&p.arrival<=now+1e-8?bus.packets[j++]:null;
    const v=tick(now,packet,imu?imu[i]:null);
    ok.push(v.ok);
    for(const [k,a] of Object.entries(channels))a.push(v[k]);
  }
  if(!imu)delete channels.mixed;
  return Object.fromEntries(Object.entries(channels).map(([k,cm])=>[k,k==='mixed'?{cm}:{cm,ok}]));
}
