// Read-only development checks. Never render forward ToF measurements.
import {join} from 'node:path';
import {read,open} from '../sweep/pool.mjs';
import {routes} from '../filament/neck-bench.mjs';
import {course} from '../filament/wires.mjs';
import {gait,kinds} from '../filament/gait.mjs';
import {earBus} from './auricle-rig.mjs';
import {earReceiver,replayEar} from './auricle.mjs';

function* fixtures(){
  for(const mode of ['turn','motion']){
    for(const i of [0,1,4,7,8,11,12,15,16,20,21,23]){
      const turn=mode==='turn';
      const {key,poses,offset}=routes(i,turn?300422:742869);
      const unit={kind:turn?'static':'walk',wearSeed:key^0x236021,offset:4+offset};
      const track=turn?poses.map(({t})=>({t,x:0,duck:0,lean:0,pitch:0,roll:0,
        yaw:35*(i%2?-1:1)*Math.sin(t*Math.PI/2)})):gait(poses,key,kinds[Math.floor(i/6)]);
      for(const [condition,params] of [['room',{}],['hard',{condition:'hard'}],['rail',{railX:2}]]){
        yield {id:i,condition,mode,lean:track.map(p=>p.lean),bus:earBus(track,key,{unit,...params})};
      }
    }
  }
}

function* dev(root){
  const dir=join(root,'records','main-all-far.arc.tile');
  const {manifest:{meta}}=open(dir);
  if(meta.size!==16||meta.opt.pitch!==10)throw Error('Unexpected source');
  for(const i of [144,161,179])for(const {id,scenes,unit:u} of read(dir,i)){
    if(scenes[0].group!=='edge'||!scenes[0].positive)throw Error('Expected a positive edge route');
    const {poses,stop}=course(scenes[0]),track=gait(poses,u.moveSeed,u.gait);
    const unit={...u,offset:u.offset+4};
    for(const condition of ['room','hard']){
      const bus=earBus(track,u.auxSeed,{unit,condition});
      yield {id,condition,stop,lean:track.map(p=>p.lean),bus};
    }
  }
}

export function summarize(rows){
  const groups={};
  for(const {id,condition,mode='dev',stop,lean,bus} of rows)for(const single of [false,true]){
    const group=mode+'-'+condition+(single?'-single':'-pair');
    const {cm,ok}=replayEar(bus,lean.length,{single});
    let total=0,off=0,opposite=0;
    for(const [j,x] of lean.entries()){
      const d=Math.abs(cm[j]-x);
      total+=d;off+=+(d>3);
      opposite+=+(Math.abs(x)>=3&&Math.abs(cm[j])>=3&&cm[j]*x<0);
    }
    const stats=groups[group]??={rows:[]};
    const k=stop===undefined?null:Math.floor((stop-.8+1e-8)*60);
    stats.rows.push({id,n:lean.length,total,off,opposite,live:ok.filter(Boolean).length,
      cutoff:k===null?null:+(Math.abs(cm[k]-lean[k])>3),anchor:+earReceiver(bus.zero).calibrated});
  }
  for(const stats of Object.values(groups)){
    const sum=k=>stats.rows.reduce((s,r)=>s+r[k],0);
    const n=sum('n');
    Object.assign(stats,{n,mae:sum('total')/n,off:sum('off'),opposite:sum('opposite'),
      live:sum('live'),anchors:sum('anchor'),cutoff:stats.rows[0].cutoff===null?null:sum('cutoff')});
  }
  return groups;
}

if(import.meta.main)console.log(JSON.stringify(summarize(process.argv[2]?dev(process.argv[2]):fixtures())));
