// Portable JSONL adapter. No probe, serial port, device name or network.
// Input: calibrated depth and orientation, an optional restricted NORMALIZED
// band already converted to the simulated scale, and optional camera spots.
// One session receives one monotonically timed walk.
import {createInterface} from 'node:readline';
import {assistance,candidate} from './channel.mjs';
import {layouts,region} from './transport.mjs';
import {compactSize} from './weak.mjs';
import {markerReceiver} from './marker.mjs';
import {bridge} from './bridge.mjs';

const fields=(q,keys)=>{
  if(!q||typeof q!=='object'||Array.isArray(q)||Object.keys(q).some(k=>!keys.includes(k)))
    throw Error('Unexpected or missing input');
};
export function instrument(options,model){
  fields(options,['height','delay','layout','head','zero','dropout']);
  const {height,delay=66,layout='trim',head='none',zero=[],dropout='instant'}=options;
  if(!['none','external','spots'].includes(head)||!Array.isArray(zero)||
    layout!=='range'&&!Object.hasOwn(layouts,layout))throw Error('Invalid instrument mode');
  const range=layout==='range';
  const indices=range?null:region(layouts[layout])(Float32Array.from({length:compactSize},(_,j)=>j));
  const fill=new Float32Array(compactSize);
  const take=assistance({height,delay,mode:range?'distance':'band',timing:candidate},model);
  const camera=head==='spots'?markerReceiver(zero):null;
  const smooth=camera?bridge(dropout):null;
  return tick=>{
    fields(tick,['t','tof',...(camera?['camera']:head==='external'?['headCm']:[])]);
    const {t,tof=null}=tick;
    let packet=null,available=false;
    if(tof!==null){
      fields(tof,['t','depth','pitch','yaw','roll',...range?[]:['counts','ambient']]);
      if(range)packet=tof;
      else{
        const {counts,ambient,...rest}=tof;
        fill.fill(0);
        if(counts!==undefined||ambient!==undefined){
          if(counts?.length!==indices.length||!Number.isFinite(ambient)||ambient<0)
            throw Error('Invalid compact packet');
          for(let j=0;j<indices.length;j++){
            if(!Number.isFinite(counts[j])||counts[j]<0)throw Error('Invalid bin');
            fill[indices[j]]=counts[j];
          }
          available=true;
        }
        // No valid band: pass an empty auxiliary region but keep the
        // complete main packet. It cannot contribute positive evidence.
        packet={...rest,counts:fill,ambient:ambient??0};
      }
    }
    let pose={cm:0,observed:false,retained:false};
    if(camera){
      if(tick.camera)fields(tick.camera,['t','arrival','spots','orientation']);
      pose=smooth(t,camera.tick(t,tick.camera??null));
    }else if(head==='external'&&tick.headCm!=null){
      pose={cm:tick.headCm,observed:true,retained:false};
    }
    const data=take(t,packet,pose.cm);
    return {...data,pose,available};
  };
}
export function session(model){
  let read=null;
  return row=>{
    try{
      if(row&&Object.hasOwn(row,'start')){
        fields(row,['start']);
        read=instrument(row.start,model);
        return {ready:true};
      }
      if(!read)throw Error('Send a start record first');
      return read(row);
    }catch(error){
      read=null;throw error;
    }
  };
}
if(import.meta.main){
  const {loadModel}=await import('./scores.mjs');
  const {join}=await import('node:path');
  const model=loadModel(join(process.argv[2],'..','sweep-20261230'));
  let feed=session(model);
  for await(const line of createInterface({input:process.stdin,crlfDelay:Infinity})){
    if(!line.trim())continue;
    try{console.log(JSON.stringify(feed(JSON.parse(line))))}
    catch(error){feed=session(model);console.log(JSON.stringify({ready:false,error:error.message}))}
  }
}
