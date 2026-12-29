// World axes: right, up, forward. All dimensions in cm, time in seconds.
// Obstacles are filled boxes specified by centre and full dimensions.
import {body} from '../model.mjs';
import {sweep} from '../contact.mjs';

const blocks=rows=>rows.map(([name,x,y,s,w,h,d],i)=>({id:'o'+(i+1),name,x,y,s,w,h,d}));
const course=(name,description,rows)=>({name,description,objects:blocks(rows)});

export const courses=[
  course('交替避让','从右侧悬杆到左肩挡板，再穿过低檐。试试接管示范，提前一点回正。',[
    ['右侧悬杆', 63,164,265,116,10,20],
    ['左肩挡板',-69,137,490,112,20,32],
    ['横跨低檐',  0,171,765,264,10,88],
    ['右肩凸箱', 69,142,1030,120,28,54]
  ]),
  course('短杆与深檐','两次前缘轮廓相同，纵深相差 192 cm。什么时候可以回正？',[
    ['短杆',64,164,245,116,12,16],
    ['深檐',64,164,760,116,12,208]
  ]),
  course('前后遮挡','先看高处的细杆何时从前景挡板后露出，再看另一侧的低箱。',[
    ['左前挡板',-59,154,340,144,32,36],
    ['后方细杆',-67,168,500,134,4,10],
    ['右前挡板', 60,154,790,144,46,32],
    ['后方低箱', 68,136,960,124,18,48]
  ]),
  course('错列窄门','三道门净宽 64 cm。开口先偏左，再偏右，最后一扇还有门楣。',[
    ['左门外沿',-100,137,295,80,86,54],
    ['左门内沿',  72,137,295,136,86,54],
    ['右门内沿', -72,137,615,136,86,54],
    ['右门外沿', 100,137,615,80,86,54],
    ['末门左沿', -86,137,960,108,86,54],
    ['末门右沿',  86,137,960,108,86,54],
    ['末门门楣',   0,165,960,64,12,54]
  ]),
  course('薄杆漏测','竖向厚度从 1 到 4 cm。改变采样密度，观察哪根杆最晚出现。',[
    ['一厘米杆', 60,163,265,136,1,2],
    ['两厘米杆',  0,175,595,260,2,4],
    ['四厘米杆',-60,163,920,136,4,4]
  ]),
  course('阶梯净空','三个同样宽的横梁，底缘依次在 187、167 和 147 cm。',[
    ['高梁',0,190,260,260,6,44],
    ['中梁',0,170,600,260,6,44],
    ['低梁',0,150,940,260,6,44]
  ]),
  course('头肩错位','肩部开口始终居中，头部开口左右交替。试试只偏头，不侧移。',[
    ['前门左肩',-85,137,345,110,22,64],
    ['前门右肩', 85,137,345,110,22,64],
    ['前门左框',-69,165,345,140,12,64],
    ['前门右框', 83,165,345,112,12,64],
    ['后门左肩',-85,137,825,110,22,64],
    ['后门右肩', 85,137,825,110,22,64],
    ['后门左框',-83,165,825,112,12,64],
    ['后门右框', 69,165,825,140,12,64]
  ]),
  course('空白校准','无障碍对照。检查相机位置、姿态和反馈，再自行添加物件。',[])
];

// A local PRNG keeps scene generation independent of sensor noise and rendering.
// At most one object per slot. Even the closest adjacent slots leave 167 cm
// between contact envelopes (233 - 40 - 2*13), for a 72 cm lateral transition.
export function generate(seed){
  let state=seed>>>0;
  const pick=(lo,hi)=>{
    state=(Math.imul(state,1664525)+1013904223)>>>0;
    return lo+Math.floor(state/4294967296*(hi-lo+1));
  };
  const rows=[];
  for(let i=0;i<4;i++){
    const s=238+265*i+pick(-16,16);
    const type=pick(0,3);
    if(type===0){
      rows.push(['横跨檐 '+(i+1),0,pick(165,181),s,260,pick(4,10),pick(16,40)]);
    }else{
      const side=pick(0,1)?1:-1,inner=pick(-5,8);
      const x=side*(64+inner),w=128;
      const [kind,y,h,d]=type===1?['肩箱',pick(132,144),pick(14,26),pick(20,40)]:
        type===2?['细杆',pick(157,170),pick(1,4),pick(2,10)]:
                 ['悬杆',pick(155,170),pick(7,14),pick(10,30)];
      rows.push([(side>0?'右':'左')+kind+' '+(i+1),x,y,s,w,h,d]);
    }
  }
  return blocks(rows);
}

// A scripted reference for course 0, never fed to a predictor.
const waypoints=[ // forward distance, lateral, lean, duck
  [0,0,0,0],[100,0,0,0],
  [215,-25,-9,0],[300,-25,-9,0],
  [455,27,1,0],[530,27,1,0],
  [690,0,0,32],[835,0,0,32],
  [977,-24,-7,0],[1080,-24,-7,0],
  [1190,0,0,0],[1200,0,0,0]
];
const clamp=(x,min,max)=>Math.min(max,Math.max(min,x));
export function demoTarget(s){
  let i=1;
  while(i<waypoints.length-1&&waypoints[i][0]<s)i++;
  const a=waypoints[i-1],b=waypoints[i];
  const u=clamp((s-a[0])/(b[0]-a[0]),0,1);
  const blend=k=>a[k]+(b[k]-a[k])*u*u*(3-2*u);
  return {x:blend(1),lean:blend(2),duck:blend(3)};
}

// 60 Hz piecewise-linear pose. Rates are illustrative simulator controls,
// not measured human capabilities. The final step may be shorter than 1/60 s.
export function step(pose,target,cfg){
  const dt=Math.min(1/60,Math.max(0,(cfg.length-pose.s)/cfg.speed));
  const s=pose.s+dt*cfg.speed;
  const move=(key,min,max,rate)=>{
    const goal=clamp(target[key]??pose[key],min,max);
    return pose[key]+clamp(goal-pose[key],-rate*dt,rate*dt);
  };
  return {t:pose.t+dt,s:s>=cfg.length-1e-8?cfg.length:s,
    x:move('x',-80,80,85),lean:move('lean',-13,13,45),duck:move('duck',0,40,70)};
}

function anatomy(cfg,pose){
  const parts=body(cfg.height-pose.duck,pose.lean);
  for(const {p} of parts){p[0]+=pose.x;p[2]+=pose.s}
  return parts;
}

// Earliest contact per (object,part) in this segment, including any initial
// overlap. A caller aggregating multiple segments owns persistent event state.
export function collide(cfg,objects,prev,next){
  const hits=[];
  const loS=Math.min(prev.s,next.s)-13,hiS=Math.max(prev.s,next.s)+13;
  let from,to;
  for(const {id,x,y,s,w,h,d} of objects){
    if(s+d/2<loS||s-d/2>hiS)continue;
    from??=anatomy(cfg,prev);to??=anatomy(cfg,next);
    const box={lo:[x-w/2,y-h/2,s-d/2],hi:[x+w/2,y+h/2,s+d/2]};
    for(let i=0;i<from.length;i++){
      const {id:part,p,r}=from[i],q=to[i].p;
      const hit=sweep(p,q,r,box);
      if(hit)hits.push({id,part,t:prev.t+hit.fraction*(next.t-prev.t),point:hit.point});
    }
  }
  return hits.sort((a,b)=>a.t-b.t);
}
