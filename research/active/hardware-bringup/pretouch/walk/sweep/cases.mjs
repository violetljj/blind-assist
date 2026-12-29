// Paired case schedules. A scene pair shares material/noise and motion seed.
// The mapping is never passed to a predictor. The exam is opt-in, not
// imported by training code, and may not be used to select parameters.
function mix(x){
  x=Math.imul(x^(x>>>16),0x85ebca6b);
  x=Math.imul(x^(x>>>13),0xc2b2ae35);
  return (x^(x>>>16))>>>0;
}
function generator(seed){
  let i=0;
  return ()=>mix(seed+Math.imul(++i,0x9e3779b9))/4294967296;
}

const scenesForRandom={fit:[4800,9701301],lab:[640,7108403],stress:[1536,8147309]};
export async function build(stage){
  if(stage==='twins')return build('lab');
  const scenes=[],units=[];
  const add=(pair,cfg)=>{
    for(const id of [2*pair,2*pair+1])units.push({id,...cfg});
  };
  if(Object.hasOwn(scenesForRandom,stage)){
    const {randomPairs}=await import('./random.mjs');
    const [count,seed]=scenesForRandom[stage],r=generator(seed+1753);
    scenes.push(...randomPairs(count,seed));
    for(let i=0;i<count;i++){
      const kind=stage==='fit'?['static','walk','walk','rough'][i%4]:null;
      const cfg={rho:r()<.35?scenes[2*i].spec.scene[0].rho:
        +(.032*(.78/.032)**r()).toFixed(4),
        ambient:Math.round(2+83*r()**2),seed:Math.floor(r()*2**30),wearSeed:Math.floor(r()*2**30)};
      const error=+(r()*5-2.5).toFixed(3);
      for(const k of kind?[kind]:['static','walk','rough']){
        add(i,{...cfg,kind:k,offset:k==='static'?0:error});
      }
    }
  }else if(stage==='legacy'||stage==='exam'){
    const legacy=stage==='legacy';
    if(legacy)scenes.push(...(await import('../occupancy/fresh.mjs')).fresh);
    else scenes.push(...(await import('./exam.mjs')).exam);
    const seeds=legacy?[911,1277,1913,2617]:[5021,7699,10177,13037];
    for(let i=0;i<scenes.length/2;i++)for(const rho of [.04,.18,.60])
      for(const ambient of [4,65])for(const [j,seed] of seeds.entries()){
        // Within a pair the mount, material and sensor noise are common.
        // Counterbalance tilt signs across pairs, not just across noise seeds.
        const wearSeed=mix(Math.imul(i+7,11393)+seed);
        for(const kind of legacy?['static']:['static','walk','rough'])
          add(i,{rho,ambient,seed,wearSeed,kind,offset:kind==='static'?0:(i+j)%2?2:-2});
      }
  }else throw Error('Unknown case schedule: '+stage);
  return {scenes,units};
}
