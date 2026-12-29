// Selected on lab/legacy only. Keep the primary, its mechanisms, and the
// optional strength proxy separate. No parameter changes between regimes.
export const RULE=Object.freeze({core:3.25,horizon:1.1,margin:.6,repeats:1});
export const DEPTH=Object.freeze({core:3.25,horizon:1.1,cut:.63,credit:.14,relief:0,caution:.08});
export const SIGNAL=Object.freeze({...DEPTH,cut:.70,credit:0});
export const expected={
  db:'66bedf40fe790087f0e411c1b17ac64a24ab639f4d7561f2f809c864ea1c029a',
  qb:'c9cd848e4acb8df641c79d7187647e42f3c952c3490e72697f6594d5cf653c6a'
};

export function panel(view,controls=false){
  const depth={D:DEPTH},strength={Q:SIGNAL};
  if(controls){
    depth.Dlock={...DEPTH,lock:true};
    depth.Daux={...DEPTH,bypass:false};
    depth.Dsolo={...DEPTH,credit:0};
    strength.Qlock={...SIGNAL,lock:true};
    strength.Qaux={...SIGNAL,bypass:false};
    strength.Qtight={...SIGNAL,credit:.28,cut:.77};
  }
  return {view,base:controls?['p1','vote','lanes','none','all','one']:['p1'],
    branches:[
      {name:'geometry',group:'full',config:{R:RULE}},
      {name:'db',group:'full',sha:expected.db,config:depth},
      {name:'qb',group:'full',sha:expected.qb,config:strength}
    ]};
}

export const attitudes=['fixed','start','imu','attitude','oracle','panel','drift','fused','skew'];
export const limited=['imu','imu/noLean','imu/rigid','imu/straight','fixed/straight',
  'imu:near60/straight','fused:near60/straight','fused:near60','fused:both60'];

// The normal operating point is the whole-zone interior gate (C). If slow,
// P is re-enabled after two clocks. No alert retiming, no state past 150 ms.
export const anchorViews=['body/straight@33+sync','bodyPanel/straight@33+sync',
  'bodyGuard/straight@33+sync','bodySkew/straight@33+sync','body:near60/straight@33+sync',
  'bodyPanel:near60/straight@33+sync','bodyGuard:near60/straight@33+sync'];

export function activePanel(view){
  const live={branch:'fifo',lag:0};
  return {view,base:['p1'],branches:[
    {name:'geometry',group:'full',config:{R:RULE}},
    {name:'db',group:'recheck',sha:expected.db,config:{liveD:live}},
    {name:'qb',group:'recheck',sha:expected.qb,config:{liveQ:live}}
  ]};
}

export const speedViews=['','+nominal','+brisk','+flow','+buffer']
  .map(v=>'body/straight@33+sync'+v);

// Unknown body offsets, contaminated IMU and depth-derived closing speed.
// Modes other than the first are diagnostic controls, not a menu to tune on.
export const primary='body/straight@33+sync+buffer';
export const deployViews=[
  primary,'fixed/straight@33+sync+buffer','body/straight+sync+buffer',
  'body/straight@33+buffer','body/straight@33+mid+buffer',
  'bodyPanel/straight@33+sync+buffer','bodyGuard/straight@33+sync+buffer',
  'bodySkew/straight@33+sync+buffer','body:near60/straight@33+sync+buffer',
  'bodyPanel:near60/straight@33+sync+buffer','bodyGuard:near60/straight@33+sync+buffer',
  primary+'+gain'
];

export function wearable(view,head=false){
  const depth={liveD:{}},strength={liveQ:{},regionalQ:{regional:true}};
  if(head)depth.regionalD={regional:true};
  return {view,base:['p1'],branches:[
    {name:'geometry',group:'online',config:{R:{}}},
    {name:'db',group:'online',sha:expected.db,config:depth},
    {name:'qb',group:'online',sha:expected.qb,config:strength}
  ]};
}
