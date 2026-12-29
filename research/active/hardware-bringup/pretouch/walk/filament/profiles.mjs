// Carrier rate never rises above the 8x8 baseline. Gain is a simulated
// effective signal scale (no change to the real emitter).
export const channels=Object.freeze({near:.0373,far:.1171,reference:1});
export const settings={
  base:{weak:true},short:{exposure:5},fill:{exposure:15},rise:{pitch:14},
  equal:{exposure:18,hz:10},ten:{exposure:22,hz:10},six:{exposure:30,hz:6},
  max:{exposure:38,hz:6},tall:{hz:10,exposure:22,pitch:14},
  lift:{hz:6,exposure:38,pitch:14},
  rigid:{mount:'rigid',pitch:-8},head:{mount:'forehead',pitch:-8},
  brow:{mount:'forehead',pitch:0},dip:{mount:'forehead',pitch:-16},
  dense:{sub:16},
  arc:{pitch:10,exposure:22,hz:10},mid:{pitch:10,exposure:38,hz:6},
  brisk:{pitch:10,exposure:18,hz:12},full:{pitch:10,exposure:15,hz:15},
  up:{pitch:18,exposure:38,hz:6},high:{pitch:18,exposure:22,hz:10},
  lean:{pitch:12,exposure:30,hz:6},track:{pitch:-8,mount:'forehead',exposure:22,hz:10},
  lock:{pitch:-8,mount:'forehead',exposure:38,hz:6},
  refine:{pitch:14,exposure:38,hz:6,sub:16},
  match:{pitch:10,exposure:18,hz:10},audit:{pitch:10,exposure:22,hz:10,sub:32},
  bands:{pitch:10,exposure:22,hz:10,order:'bands'},
  flood:{pitch:10,exposure:22,hz:10,sub:48},
  gold:{pitch:6,exposure:12,hz:15,sub:32},
  fix:{pitch:10,exposure:12,hz:15}
};
export function optics(key){
  const [channel,mode,flag,...rest]=key.split('.');
  if(!Object.hasOwn(channels,channel)||!Object.hasOwn(settings,mode)||
     flag!==undefined&&!['weak','tile'].includes(flag)||rest.length)throw Error('Unknown acquisition key '+key);
  return {...settings[mode],gain:channels[channel],...(flag?{weak:flag==='tile'?'tile':true}:{})};
}
export const groups={all:['rod','mix','edge','quiet'],rod:['rod'],head:['mix','edge'],
  common:['rod','mix','quiet'],guard:['rod','quiet'],wire:['wire']};
export function identify(key){
  const [batch,scope,...parts]=key.split('-');
  if(!Object.hasOwn(groups,scope)||parts.length!==1)throw Error('Bad study key');
  return {batch,scope,groups:groups[scope],opt:optics(parts[0])};
}
