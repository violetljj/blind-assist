// Synthetic development data only. Never pass metadata, geometry, seeds,
// labels or future waypoints to a policy. Distances in cm, speed in cm/s.
import {prepare} from '../engine.mjs';
import {logPath} from '../run.mjs';

const families=[
  '细暗悬杆','窄吊牌','肩侧凸箱','横跨低梁','深檐','高垂板',
  '同深双悬臂','错层肩箱','前板遮后杆','错高分段檐','门楣双吊牌','亮背板细杆'
];

// Local Mulberry32; no dependence on sensor RNG, Math.random or invocation order.
function integers(seed){
  return (lo,hi)=>{
    seed=(seed+0x6d2b79f5)>>>0;
    let t=Math.imul(seed^(seed>>>15),1|seed);
    t^=t+Math.imul(t^(t>>>7),61|t);
    return lo+Math.floor(((t^(t>>>14))>>>0)/4294967296*(hi-lo+1));
  };
}

// Draw motion before choosing which side the obstacle is on. The early pose
// sets an approximate reference for placement. Do NOT retarget to later drift.
function path(r){
  if(r(1,4)===1)return {x:0,lean:0,duck:0,motion:'straight'};
  const x=r(0,3)?r(-26,26):0,lean=r(0,1)?r(-8,8):0,duck=r(0,2)?0:r(3,18);
  const motion=[{s:r(8,45),x,lean,duck}];
  if(r(1,6)===1){
    const s=r(112,158),delta=(r(0,1)?1:-1)*r(1,3);
    const key=['x','lean','duck'][r(0,2)];
    const goal={x:x+delta,lean:lean+delta,duck:Math.abs(duck+delta)};
    motion.push({s,[key]:goal[key]});
  }
  return {x,lean,duck,motion};
}

function proposal(family,r){
  const cfg={height:r(152,193),speed:r(76,156)};
  const {x,lean,duck,motion}=path(r);
  const X=x+lean,H=cfg.height-duck,side=r(0,1)?1:-1;
  const F=r(187,319); // front, not centre
  const even=(a,b)=>2*r(Math.ceil(a/2),Math.floor(b/2));
  const material=()=>r(4,90)/100;
  const box=(id,name,x,y,w,h,d,f=F,rho=material())=>({id,name,x,y,s:f+d/2,w,h,d,rho});
  const background=[];
  let hit,miss;

  // The inner end of the arm is measured from the head or shoulder midline.
  // Mix shallow clips and central strikes, near misses and generous clearance.
  function lateral(y,w,h,d,{shoulder=false,rho=material()}={}){
    const centre=shoulder?x:X,radius=shoulder?26:10;
    const inner=r(0,1)?radius-r(1,4):r(shoulder?0:-Math.min(6,w/2),radius-5);
    const outer=radius+(r(0,1)?r(1,5):r(6,25));
    hit=box('target',family,centre+side*(inner+w/2),y,w,h,d,F,rho);
    miss={...hit,x:centre+side*(outer+w/2)};
  }

  function overhead(w,h,d){
    const inside=r(0,1)?r(1,4):r(5,21);
    const outside=r(0,1)?r(1,5):r(6,Math.min(25,210-H-h/2));
    hit=box('target',family,X+r(-Math.min(14,w/2),Math.min(14,w/2)),H-inside+h/2,w,h,d);
    miss={...hit,y:H+outside+h/2};
  }

  switch(family){
    case '细暗悬杆':
      lateral(H-r(7,20),even(24,122),r(1,4),even(2,12),{rho:r(2,12)/100});
      break;
    case '窄吊牌':{
      const h=even(26,54);
      lateral(H-r(13,24)+h/2,even(2,16),h,even(2,16));
      break;
    }
    case '肩侧凸箱':
      lateral(H-r(33,47),even(24,104),r(7,25),even(6,64),{shoulder:true});
      break;
    case '横跨低梁':
      overhead(even(106,266),even(4,20),even(4,52));
      break;
    case '深檐':
      overhead(even(54,216),even(6,20),even(66,Math.min(170,386-F)));
      break;
    case '高垂板':{
      const h=even(40,78);
      lateral(H-r(39,55)+h/2,even(6,74),h,even(2,24),{shoulder:true});
      break;
    }
    case '同深双悬臂':{
      const y=H-r(8,18),h=r(2,16),d=even(2,36),w=even(18,106);
      lateral(y,even(22,112),h,d);
      // Keep a genuine empty interval in *both* examples, including head-on hits.
      const gap=r(19,38);
      background.push(box('other','另一悬臂',X-side*(gap+w/2),y,w,h,d));
      break;
    }
    case '错层肩箱':{
      lateral(H-r(34,46),even(18,84),r(8,24),even(8,42),{shoulder:true});
      const w=even(24,94);
      background.push(box('other','另一肩箱',x-side*(r(29,49)+w/2),H-r(34,46),w,r(9,24),
        even(8,36),F+(r(0,1)?1:-1)*r(17,62)));
      break;
    }
    case '前板遮后杆':{
      lateral(H-r(8,16),even(68,122),r(1,7),even(2,12));
      const w=even(32,96);
      background.push(box('near','侧前挡板',X+side*(r(12,25)+w/2),H-r(12,18),w,
        r(12,22),even(4,14),F-r(32,Math.min(108,F-120))));
      break;
    }
    case '错高分段檐':{
      const h=even(4,18),d=even(6,52);
      overhead(even(20,82),h,d);
      for(const sign of [-1,1]){
        const w=even(16,54);
        background.push(box(sign<0?'left':'right','相邻檐段',
          hit.x+sign*(hit.w/2+r(13,22)+w/2),H+r(3,Math.min(22,210-H-h/2))+h/2,w,h,d));
      }
      break;
    }
    case '门楣双吊牌':{
      const h=even(10,24),d=even(2,12),w=even(4,16);
      lateral(H-h/2,even(4,18),h,d);
      background.push(box('other','另一吊牌',X-side*(r(19,36)+w/2),H-h/2,w,h,d),
        box('top','高门楣',X+r(-12,12),H+r(15,Math.min(29,210-H)),even(146,242),4,even(4,22)));
      break;
    }
    case '亮背板细杆':{
      lateral(H-r(8,17),even(42,114),r(1,6),even(2,12));
      background.push(box('back','高位背板',X+r(-26,26),H+r(14,Math.min(33,210-H)),
        even(120,252),even(8,22),even(4,22),F+hit.d+r(16,146),r(60,94)/100));
      break;
    }
    default:throw Error('Unknown family '+family);
  }

  const positive={scene:[hit,...background],motion,cfg};
  // No shared mutable objects: callers may override materials for one replay.
  const negative={scene:[miss,...background.map(o=>({...o}))],
    motion:Array.isArray(motion)?motion.map(p=>({...p})):motion,cfg:{...cfg}};
  return [positive,negative];
}

// Only the v2 continuous judge assigns labels. Replay the same 60 Hz prefix
// for both geometries. Continue after first touch to reject any distractor hit.
function accepted([a,b]){
  const {cfg,objects,poses}=prepare(a);
  const yes=logPath(cfg,objects),no=logPath(cfg,prepare(b,false).objects);
  for(const p of poses){
    if(p.s>400)break;
    yes.add(p);
    no.add(p);
  }
  return !no.events.length&&yes.events.length>0&&yes.events.every(e=>e.id==='target')
    &&(yes.events.length===1||yes.events[1].t>yes.events[0].t+1e-8);
}

export function randomPairs(n,seed){
  if(!Number.isSafeInteger(n)||n<0)throw RangeError('n must be a non-negative integer');
  if(!Number.isInteger(seed)||seed<0||seed>0xffffffff)throw RangeError('seed must be uint32');
  const r=integers(seed),order=[...families],out=[];
  for(let variant=0;variant<n;variant++){
    const i=variant%order.length;
    if(!i)for(let j=order.length-1;j>0;j--){
      const k=r(0,j);
      [order[j],order[k]]=[order[k],order[j]];
    }
    const family=order[i];
    let pair;
    for(let attempt=0;attempt<32;attempt++){
      const candidate=proposal(family,r);
      if(accepted(candidate)){pair=candidate;break}
    }
    if(!pair)throw Error('No valid pair: '+JSON.stringify({seed,variant,family}));
    pair.forEach((spec,j)=>out.push({id:out.length,group:'random',family,variant,spec,positive:j===0}));
  }
  return out;
}
