// Offline pose driver and scorer. cm only crosses into the collision chain.
import assert from 'node:assert/strict';
import {course} from '../filament/wires.mjs';
import {gait} from '../filament/gait.mjs';
import {neckTrace} from '../filament/neck.mjs';
import {pixelMarker} from '../filament/pixels-camera.mjs';
import {variants} from '../filament/bridge.mjs';

export function bodyMotion(entry,i,{opt}){
  const {unit:u}=entry;
  const route=course(entry.scenes[i]);
  const poses=gait(route.poses,u.moveSeed,u.gait);
  const unit={kind:u.kind,wearSeed:u.wearSeed,offset:u.offset+opt.pitch-6};
  return {poses,unit,seed:u.auxSeed,stop:route.stop};
}

export function originals({poses,unit,seed}){
  const room=pixelMarker(poses,seed,{name:'normal',unit,light:'room'});
  return {
    tags:{cm:variants(room).fade,ok:room.map(v=>v.ok)},
    fused:{cm:neckTrace(poses,seed,{name:'normal',unit}).fused}
  };
}

export function cues({poses,stop},streams){
  const heads={},diagnostics={};
  const deadline=poses.findLastIndex(p=>p.t<=stop-.8+1e-8);
  for(const [name,{cm,ok}] of Object.entries(streams)){
    assert.equal(cm.length,poses.length);
    if(ok)assert.equal(ok.length,poses.length);
    let total=0,off=0,large=0,wrong=0,badOn=0,live=0;
    const n=poses.length;
    for(let j=0;j<n;j++){
      const x=cm[j],truth=poses[j].lean,err=Math.abs(x-truth);
      assert.ok(Number.isFinite(x)&&Math.abs(x)<=13+1e-8);
      total+=err;
      off+=+(err>3);large+=+(err>6);
      wrong+=+(Math.abs(truth)>=3&&Math.abs(x)>=3&&truth*x<0);
      if(ok?.[j]){live++;badOn+=+(err>3)}
    }
    const at=deadline<0?null:Math.abs(poses[deadline].lean-cm[deadline]);
    diagnostics[name]={n,total,off,large,wrong,badOn,live,hasFlag:!!ok,at};
    heads[name]=name==='centre'?null:cm;
  }
  return {heads,diagnostics};
}
export const zero=({poses})=>({cm:poses.map(()=>0)});
export function edges(source,size){
  if(source!=='dev'||size!==16)throw Error('Expected old edge block range');
  return Array.from({length:576/size},(_,i)=>2304/size+i);
}
