// Portable single-pass receiver. No filesystem or device access inside
// session(). Counts use the simulated scale, not a vendor register dump.
import {createInterface} from 'node:readline';
import {join} from 'node:path';
import {receiver} from '../sweep/wearable.mjs';
import {optics} from '../filament/profiles.mjs';
import {validate} from '../filament/shoot.mjs';
import {loadModel} from '../filament/scores.mjs';
import {readout,layers} from './chain.mjs';
import {selected} from './selected.mjs';
import {blend} from './blend.mjs';
import {balance} from './background.mjs';

const profile=validate(optics('far.arc.tile'));
const keys=(o,fields)=>{
  if(!o||typeof o!=='object'||Array.isArray(o)||Object.keys(o).some(k=>!fields.includes(k)))
    throw Error('Unexpected input');
};
function image(packet,rest=false){
  keys(packet,rest?['pixels','orientation']:['pixels','orientation','t','arrival']);
  const {pixels,orientation}=packet;
  keys(orientation,['pitch','roll','yaw']);
  if(!['pitch','roll','yaw'].every(k=>Number.isFinite(orientation[k])))throw Error('Bad orientation');
  if(pixels instanceof Uint8Array&&pixels.length===6912)return packet;
  if(!Array.isArray(pixels)||pixels.length!==6912)throw Error('Expected 96 by 72 grayscale');
  for(const x of pixels)if(!Number.isInteger(x)||x<0||x>255)throw Error('Bad grey pixel');
  return {...packet,pixels:Uint8Array.from(pixels)};
}

export function stream(start,model){
  keys(start,['height','head','zero','background']);
  const {height,head='none',zero=[],background='nominal'}=start;
  if(!['nominal','robust'].includes(background))throw Error('Unknown background mode');
  if(!['none','outline','limited','external'].includes(head))throw Error('Unknown head stream');
  const visual=head==='outline'||head==='limited';
  if(!Array.isArray(zero)||zero.length>5||!visual&&zero.length)throw Error('Unexpected rest frames');
  const camera=visual?blend(zero.map(v=>image(v,true))):null;
  const {tick,cfg}=receiver({height,delay:66},profile);
  const method=selected(),peaks=readout(profile,{three:method.make(profile)});
  const make=layers(cfg,model),baseline=make('trim');
  const three=make('three',{...method,filter:(p,f,hits)=>hits.length?method.filter(p,f,hits):[]});
  return row=>{
    keys(row,['t','tof',...(visual?['camera']:head==='external'?['headCm']:[])]);
    const {t,tof}=row;
    let measured=null,available=false;
    if(tof!=null){
      keys(tof,['t','pitch','roll','yaw','depth','counts','ambient']);
      const {counts,ambient,...rest}=tof;
      if(counts!==undefined||ambient!==undefined){
        if(!(Array.isArray(counts)||ArrayBuffer.isView(counts))||counts.length!==576||
          !Number.isFinite(ambient)||ambient<0)throw Error('Bad count window');
        for(const v of counts)if(!(Number.isFinite(v)&&v>=0))throw Error('Invalid count');
        available=true;
      }
      measured=rest;
    }
    const {p,f,health}=tick(t,measured);
    let cm=0,ok=false;
    if(camera){
      const estimate=camera(t,row.camera==null?null:image(row.camera));
      ok=estimate.ok;
      cm=head==='outline'?estimate.cm:estimate.limited;
    }else if(head==='external'&&row.headCm!=null){
      cm=row.headCm;ok=true;
      if(!Number.isFinite(cm)||Math.abs(cm)>13)throw Error('Head outside limits');
    }
    // No weak window on this frame -> neither a new peak nor a fake
    // empty observation in history. Reset at the next measurement gap.
    const ambient=available?balance(tof,background).ambient:null;
    const hits=available?peaks(p,f,tof.counts,ambient):{trim:[],three:[]};
    const frame=f?{main:f,hits}:null;
    const base=baseline(p,frame,cm);
    const answer=three(p,frame,cm);
    return {t,base,answer,added:answer!==base,available,ambient,pose:{cm,ok},health};
  };
}
export function session(model){
  let next=null;
  return row=>{
    try{
      if(row&&Object.hasOwn(row,'start')){
        keys(row,['start']);
        next=stream(row.start,model);
        return {ready:true};
      }
      if(!next)throw Error('Expected start');
      return next(row);
    }catch(e){next=null;throw e}
  };
}

if(import.meta.main){
  const feed=session(loadModel(join(process.argv[2],'..','sweep-20261230')));
  for await(const line of createInterface({input:process.stdin,crlfDelay:Infinity})){
    if(!line.trim())continue;
    let value;
    try{value=feed(JSON.parse(line))}
    catch(e){
      console.log(JSON.stringify({ready:false,error:e.message}));
      process.exitCode=1;
      break;
    }
    console.log(JSON.stringify(value));
  }
}
