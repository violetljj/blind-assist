// One synthetic image shared by all compared extractors. Frame-level
// association is assessed only AFTER extraction, never used to select a pair.
import {routes} from './neck-bench.mjs';
import {gait,kinds} from './gait.mjs';
import {pixelBuses,conditions} from './pixels-camera.mjs';
import {thresholdReader,meanRim,extractSpots} from './pixels.mjs';
import {locate,replayMarkers} from './marker.mjs';

export function match(spots,truth){
  if(spots.length!==2||truth.length!==2)return false;
  const near=(i,j)=>Math.hypot(spots[i][0]-truth[j][0],spots[i][1]-truth[j][1])<=2;
  return near(0,0)&&near(1,1)||near(0,1)&&near(1,0);
}

function counters(){
  return {rest:0,frames:0,both:0,rawPair:0,correctRaw:0,issued:0,wrong:0,
    wrongAbsent:0,ambiguous:0,ticks:0,valid:0,abs:0,age:0,over5:0,sideError:0};
}
const side=x=>Math.abs(x)<3?0:Math.sign(x);
function measure(c,packet,truth,rest){
  if(rest){c.rest++;return}
  c.frames++;
  c.both+=truth.length===2;
  const seen=match(packet.spots,truth);
  c.rawPair+=packet.spots.length===2;
  c.ambiguous+=packet.spots.length>2;
  c.correctRaw+=seen;
  if(locate(packet)!==null){
    c.issued++;
    if(!seen){
      c.wrong++;
      c.wrongAbsent+=truth.length<2;
    }
  }
}

function assess(c,poses,bus){
  const rows=replayMarkers(bus,poses.length);
  for(const [i,{cm,ok,age}] of rows.entries()){
    c.ticks++;
    c.valid+=ok;
    c.age+=ok?age:0;
    const x=poses[i].lean;
    const delta=Math.abs(cm-x);
    c.abs+=delta;
    c.over5+=delta>5;
    c.sideError+=side(cm)!==side(x);
  }
}

export function pixelStudy(stage='dev'){
  if(!['dev','check'].includes(stage))throw Error('Bad study stage');
  const [n,seed]=stage==='dev'?[12,621419]:[48,964021];
  const detectors={fixed:thresholdReader(),ring:meanRim,guard:extractSpots};
  const names=Object.keys(detectors),readers=Object.values(detectors),results={};
  let rendered=0;
  for(let i=0;i<n;i++){
    const {poses:p,key,offset}=routes(i,seed);
    const poses=gait(p,key,kinds[i%4]);
    const kind=['static','walk','rough'][Math.floor(i/4)%3];
    const unit={kind,offset,wearSeed:key^0x7ed26fe9};
    for(const light of conditions){
      const row=results[light]??=Object.fromEntries(names.map(k=>[k,counters()]));
      const buses=pixelBuses(poses,key,{name:'normal',unit,light},readers,
        (j,p,truth,rest)=>measure(row[names[j]],p,truth,rest));
      rendered+=buses[0].zero.length+buses[0].packets.length;
      for(const [j,bus] of buses.entries())assess(row[names[j]],poses,bus);
    }
  }
  for(const methods of Object.values(results))for(const c of Object.values(methods)){
    c.mae=c.abs/c.ticks;
    c.meanAge=c.valid?c.age/c.valid:null;
    c.coverage=c.valid/c.ticks;
  }
  return {stage,n,seed,rendered,results};
}
if(import.meta.main)console.log(JSON.stringify(pixelStudy(process.argv[2])));
