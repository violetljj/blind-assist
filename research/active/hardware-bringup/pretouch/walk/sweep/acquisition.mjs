// Numerical resolution is not sensor resolution. Always 8×8. Four
// slot assignments are hypothetical, not a vendor's readout order.
const interlaced=Array.from({length:64},(_,k)=>(k&1)+2*((k>>3)&1));
const bands=Array.from({length:64},(_,k)=>3-Math.floor(k/16));
const forehead=angle=>({sub:12,exposure:12,slots:interlaced,
  head:{pitch:angle},pairs:132});
export const profiles=Object.freeze({
  headzero:forehead(0),
  headmid:forehead(-8),
  head:{...forehead(-8),pairs:1020},
  glance:{...forehead(-8),pairs:60,glance:22},
  headlow:forehead(-16),
  dense:{sub:8,exposure:15},
  fine:{sub:16,exposure:15},
  short:{sub:12,exposure:5,slots:interlaced},
  four:{sub:12,exposure:12,slots:interlaced},
  bands:{sub:12,exposure:12,slots:bands},
  field:{sub:12,exposure:12,slots:interlaced}
});

export function sourceFor(stage){
  if(stage==='field'||stage==='head')return 'stress';
  if(Object.hasOwn(profiles,stage))return 'lab';
  return stage;
}

export function slotLag(slot,exposure){
  return (3-slot)*(exposure+1)/1000;
}

export function timeOverride(record,ms){
  if(!Number.isInteger(ms)||ms<0||ms>500)throw Error('Invalid delivery delay');
  if(!record.profile&&ms<100)throw Error('Missing optical tail for early delivery');
  return {...record,delay:ms};
}

// Keep simulated angular and translation perturbations paired to the torso.
// Only a dedicated sensitivity run requests a large independent glance.
export function mountInputs({kind,wearSeed,offset},profile){
  if(!profile?.head)return [kind,wearSeed,offset];
  return [kind,wearSeed,offset+(profile.head.pitch-6),
    profile.glance?(wearSeed%2?1:-1)*profile.glance:0];
}
