// Replay a synthetic pair by zero-based row index. The stream is unlabelled.
import {join} from 'node:path';
import {read,json} from '../sweep/pool.mjs';
import {course} from '../filament/wires.mjs';
import {region,layouts} from '../filament/transport.mjs';
import {bodyMotion} from './head.mjs';
import {silhouetteBus} from './silhouette-camera.mjs';
import {session} from './stream.mjs';
import {loadModel} from '../filament/scores.mjs';

const cut=region(layouts.trim);
export function* packets(a,i,opt,head='none',background='nominal'){
  const scene=a.scenes[i],record=a.records[i],route=course(scene);
  let bus;
  if(head==='outline'||head==='limited'){
    const {poses,seed,unit}=bodyMotion(a,i,{opt});
    bus=silhouetteBus(poses,seed,{unit});
  }else if(head!=='none')throw Error('Unknown example head channel');
  yield {start:{height:route.cfg.height,head,background,zero:bus?.zero??[]}};
  let k=0,j=0;
  for(const {t} of route.poses){
    const row={t},frame=record.frames[k];
    if(frame&&frame.raw.t+.066<=t+1e-8){
      const {raw,measured}=frame;
      row.tof={...measured,t:raw.t,depth:raw.depth,counts:cut(raw.band),ambient:raw.ambient};
      k++;
    }
    const pic=bus?.packets[j];
    if(pic&&pic.arrival<=t+1e-8){row.camera=pic;j++}
    yield row;
  }
}

export const encode=row=>JSON.stringify(row,(_,v)=>ArrayBuffer.isView(v)?Array.from(v):v);
if(import.meta.main){
  const [out,idx,side,head='none',format='trace',background='nominal']=process.argv.slice(2);
  const dir=join(out,'records','fresh'),{size,n,opt}=json(join(dir,'plan.json')).meta;
  const index=Number(idx),i=Number(side);
  if(!Number.isInteger(index)||index<0||index>=n||!['trace','export'].includes(format))
    throw Error('Expected row 0..'+(n-1)+' and trace or export');
  const a=read(dir,Math.floor(index/size))[index%size];
  if(!Number.isInteger(i)||!a.scenes[i])throw Error('Unknown side');
  const feed=session(loadModel(join(out,'..','sweep-20261230')));
  let prior=false;
  for(const row of packets(a,i,opt,head,background)){
    if(format==='export'){console.log(encode(row));continue}
    const x=feed(row);
    if(x.ready)continue;
    const {answer,t,added,pose}=x,active=Math.max(answer.left,answer.right)>=.45;
    if(active&&!prior)console.log(JSON.stringify({t,added,pose,answer}));
    prior=active;
  }
}
