// Stateful primary input boundary. No scene, nominal speed, path, contact,
// seed or absolute translation is accepted. This layer contains no I/O.
// Units: seconds at the same clock origin, centimetres, degrees. Tick at
// 60 Hz, delivering one new 15 Hz packet after its complete acquisition.
import {closingSpeed} from './travel.mjs';
import {deskew} from './condition.mjs';
import {profiles} from './acquisition.mjs';
import {project} from './optical.mjs';
import {predictor} from './online.mjs';
import {planeBias} from './panel.mjs';

const EPS=1e-8;
const allowed=['t','pitch','yaw','roll','depth','signal'];

function validate(raw,signal){
  if(!raw||typeof raw!=='object'||Object.keys(raw).some(k=>!allowed.includes(k)))
    throw Error('Unexpected sensor fields');
  for(const k of ['t','pitch','roll','yaw'])if(!Number.isFinite(raw[k]))throw Error('Invalid '+k);
  if(raw.t<0||Math.abs(raw.pitch)>=90)throw Error('Out of range exposure or tilt');
  for(const k of signal||raw.signal!==undefined?['depth','signal']:['depth']){
    const values=raw[k];
    if(!values||values.length!==64)throw Error('Expected 64 values for '+k);
    for(const v of values)if(!Number.isFinite(v)||v<0||k==='depth'&&v>500)
      throw Error('Invalid '+k+' value');
  }
}

// A stationary, pre-route board measurement. Use only five arrays of depth
// and the corresponding IMU orientation, never a plane normal from the simulator.
export function fitBoard(board){
  if(!board||Object.keys(board).some(k=>!['pitch','yaw','roll','depths','weight'].includes(k))||
      !Array.isArray(board.depths)||board.depths.length!==5||![0,.5,1].includes(board.weight))
    throw Error('Expected five board frames and yaw weight 0, 0.5 or 1');
  const {pitch,yaw,roll,depths,weight}=board;
  const frames=Array.from(depths,depth=>{
    const packet={t:0,pitch,yaw,roll,depth};
    validate(packet,false);
    return packet;
  });
  const fix=planeBias(frames,{pitch,yaw,roll});
  if(!fix)throw Error('Board fit rejected');
  return Object.freeze({pitch:fix.pitch,yaw:fix.yaw*weight,rms:fix.rms});
}

export function receiver(options={},timingProfile=profiles.field,offsetAt=null){
  const hz=timingProfile.hz??15;
  if(!(hz>0&&hz<=15)||!Number.isFinite(timingProfile.exposure)||timingProfile.exposure<=0||
     timingProfile.slots&&(timingProfile.slots.length!==64||
       !Array.from(timingProfile.slots).every(k=>Number.isInteger(k)&&k>=0&&k<=3)||
       4*timingProfile.exposure+3>=1000/hz))throw Error('Invalid slot timing');
  if(Object.keys(options).some(k=>!['height','mount','delay','signal','timing','board'].includes(k)))
    throw Error('Unexpected configuration field');
  const {height,mount='chest',delay=33,signal=false,timing='sync'}=options;
  const head=mount==='forehead';
  if(!Number.isFinite(height)||height<150||height>195||!head&&mount!=='chest'||
     !Number.isInteger(delay)||delay<0||delay>500||typeof signal!=='boolean'||
     !['sync','mid','end'].includes(timing))throw Error('Invalid wearable calibration');
  const cfg=Object.freeze({height,mount,delay,speed:120,res:8,fov:45,pitch:head?-8:6,hold:850});
  const alignment=options.board===undefined?null:fitBoard(options.board);
  const rate=closingSpeed(),history=[];
  let prior=null,s=0,speed=cfg.speed,before=null;

  function tick(now,packet=null){
    if(!Number.isFinite(now)||now<0||(before===null?now!==0:now<=before))
      throw Error('Clock must start at zero and increase');
    if(packet!==null){
      validate(packet,signal);
      if(packet.t+delay/1000>now+EPS||prior&&packet.t<=prior.t)
        throw Error('Undelivered or repeated frame');
      if(now-packet.t-delay/1000>.066667+EPS)throw Error('Expired frame');
    }
    s+=(now-(before??0))*speed;
    before=now;
    history.push({t:now,s,speed});
    while(history.length>1&&history[1].t<now-.6)history.shift();
    let f=null;
    if(packet!==null){
      const {t,roll}=packet;
      const pitch=alignment?packet.pitch+alignment.pitch:packet.pitch;
      const yaw=alignment?packet.yaw+alignment.yaw:packet.yaw;
      const a=history.findLast(o=>o.t<=t);
      const origin=a.t===t?a.s:a.s+(t-a.t)*a.speed;
      // Optional rigid offset is derived from the reported attitude alone.
      const [x,y,z]=offsetAt?offsetAt({pitch,yaw,roll}):[0,head?-10:-41,16];
      const raw=project(packet,{pitch,yaw,roll,s:origin+z,y:height+y,x});
      const view=raw.views[0];
      view.depth=Object.freeze(Array.from(view.depth));
      if(signal)view.signal=Object.freeze(Array.from(packet.signal));
      const points=prior&&timing!=='end'?deskew(raw,prior,timingProfile,timing,view):
        Object.freeze(raw.points.map(Object.freeze));
      f=Object.freeze({t,views:Object.freeze([Object.freeze(view)]),points});
      speed=rate(f);
      history.at(-1).speed=speed;
      prior=f;
    }
    const p=Object.freeze({t:now,s,rate:Math.min(195,speed+10),x:0,duck:0,lean:0});
    const age=prior?now-prior.t:null;
    const overdue=now-(prior?.t??0)-delay/1000>1/hz+EPS;
    const health=overdue?'gap':!prior?'starting':prior.points.length?'receiving':'empty';
    return {p,f,speed,health,age};
  }
  return {cfg,tick,alignment};
}

export function wearable(calibration,model=null,options={}){
  const input=receiver({...calibration,signal:!!model?.quality});
  const decide=predictor(input.cfg,model,options);
  const tick=(now,packet=null)=>{
    const {p,f,speed,health,age}=input.tick(now,packet);
    return {t:now,speed,health,age,answer:decide(p,f)};
  };
  return Object.assign(tick,{alignment:input.alignment});
}
