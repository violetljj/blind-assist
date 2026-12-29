// Frozen axes shared by runner, analysis and single-case replay.
export const pitchGrid=[-6,0,6,12];
export const splitGrid=[0,6,-6,12,-12];
export const rhoGrid=[.04,.18,.60];
export const lightGrid=[4,65];
export const seeds={tune:[29,73],check:[113,307]};
export const singles=[
  [4,'fixed'],[8,'fixed'],[16,'fixed'],[4,'equal'],[16,'equal']
];
export const layouts=['pair','dual'];
export const models=['single','memory','confirm','refine'];
export const geometry=[4,8,16];

export function* exposures(unit){
  for(const pitch of pitchGrid){
    if(unit.kind==='ideal'){
      for(const res of geometry)yield {pitch,mount:'chest',split:0,res,mode:'ideal',lattice:32};
    }else if(unit.kind==='dense'){
      for(const res of geometry)yield {pitch,mount:'chest',split:0,res,mode:'fixed',lattice:64};
    }else{
      for(const [res,mode] of singles)yield {pitch,mount:'chest',split:0,res,mode,lattice:32};
      for(const mount of layouts)for(const split of splitGrid)
        yield {pitch,mount,split,res:8,mode:'fixed',lattice:32};
    }
  }
}
export function strategies(unit,a){
  if(unit.kind!=='main')return ['memory'];
  if(a.mount!=='chest')return a.split===0?['memory']:['memory','division'];
  return a.res===8?models:['memory'];
}
export function* tasks(scenes){
  for(const scene of scenes){
    const id=scene.id;
    const [seed]=seeds[scene.split];
    yield {id,kind:'ideal',ambient:4,seed,rho:.18};
    yield {id,kind:'dense',ambient:4,seed,rho:.18};
    for(const ambient of lightGrid)for(const seed of seeds[scene.split])for(const rho of rhoGrid)
      yield {id,kind:'main',ambient,seed,rho};
  }
}
