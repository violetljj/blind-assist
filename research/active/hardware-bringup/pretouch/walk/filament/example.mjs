// Extract a single paired example from the cached main comparison.
// Neither the target location nor the simulated body is in the JSONL feed.
import {join} from 'node:path';
import {read,open} from '../sweep/pool.mjs';
import {course} from './wires.mjs';
import {gait} from './gait.mjs';
import {pixelBuses} from './pixels-camera.mjs';
import {extractSpots} from './pixels.mjs';
import {layouts,region} from './transport.mjs';
import {loadModel} from './scores.mjs';
import {instrument} from './instrument.mjs';

const key='main-all-far.arc.tile';
export function get(root,id){
  const dir=join(root,'records',key);
  const {manifest}=open(dir,false),{size,n}=manifest.meta;
  if(!Number.isInteger(id)||id<0||id>=n)throw Error('No such pair');
  const row=read(dir,Math.floor(id/size))[id%size];
  if(row.id!==id)throw Error('Pair index drift');
  return row;
}
export function* stream(entry,idx,light=null){
  const scene=entry.scenes[idx],record=entry.records[idx],{poses,cfg}=course(scene);
  const opt={height:cfg.height,delay:66,layout:'trim'};
  let camera=null;
  if(light){
    const u=entry.unit;
    const path=gait(poses,u.moveSeed,u.gait);
    const [b]=pixelBuses(path,u.auxSeed,{light,name:'normal',unit:{...u,offset:u.offset+4}},[extractSpots]);
    camera=b.packets;
    Object.assign(opt,{zero:b.zero,head:'spots',dropout:'fade'});
  }
  yield {start:opt};
  const take=region(layouts.trim);
  let i=0,c=0;
  for(const {t} of poses){
    const z={t},frame=record.frames[i];
    if(frame&&frame.raw.t+.066<=t+1e-8){
      const {t,depth,ambient,band}=frame.raw;
      z.tof={t,...frame.measured,depth:Array.from(depth),ambient,counts:Array.from(take(band))};
      i++;
    }
    if(camera&&camera[c]?.arrival<=t+1e-8)z.camera=camera[c++];
    yield z;
  }
}
export function trace(entry,idx,model,light=null){
  const rows=stream(entry,idx,light);
  const step=instrument(rows.next().value.start,model);
  const start={base:null,answer:null},events=[];
  let count=0,frames=0,shift=0;
  for(const row of rows){
    const r=step(row);
    count++;frames+=+(!!row.tof);
    if(r.pose.retained)shift++;
    for(const k of ['base','answer']){
      const a=r[k];
      if(Math.max(a.left,a.right)>=.45&&start[k]===null){
        start[k]=row.t;
        events.push({channel:k,t:row.t,captured:a.captured,point:a.source,head:r.pose,extra:k==='answer'&&r.added});
      }
    }
  }
  // A request is not necessarily attributed to the actual target.
  return {count,frames,retained:shift,first:start,events};
}
if(import.meta.main){
  const [root,number='77',side='0',mode='trace',light]=process.argv.slice(2);
  const row=get(root,Number(number)),idx=Number(side);
  if(![0,1].includes(idx)||!row.scenes[idx]||!['trace','export'].includes(mode))
    throw Error('Expected <root> [pair index] [0 or 1] [trace or export] [room, mixed or backlit]');
  if(mode==='export'){
    for(const packet of stream(row,idx,light))console.log(JSON.stringify(packet));
  }else console.log(JSON.stringify(trace(row,idx,loadModel(join(root,'..','sweep-20261230')),light)));
}
