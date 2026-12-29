// A bounded camera dropout bridge. The input already comes from the
// causal marker decoder. An older estimate never becomes a fresh reading.
export function bridge(style='fade'){
  if(!['instant','hold','fade'].includes(style))throw Error('Unknown dropout policy');
  let previous=-Infinity,seen=-Infinity,cm=0;
  return (now,sample)=>{
    if(!Number.isFinite(now)||now<=previous||typeof sample?.ok!=='boolean')
      throw Error('Bad camera clock');
    previous=now;
    if(sample.ok){
      if(!Number.isFinite(sample.cm)||Math.abs(sample.cm)>13||
         !(sample.age>=0&&sample.age<=13/60+1e-8&&sample.age<=now+1e-8))
        throw Error('Unreleased marker');
      const captured=now-sample.age;
      if(captured<seen-1e-8)throw Error('Out of order marker');
      cm=sample.cm;seen=captured;
    }
    const age=now-seen;
    const weight=sample.ok?1:style==='instant'||age>=.50?0:style==='hold'?1:
      Math.min(1,(.50-age)/(.50-13/60));
    return {cm:weight*cm,observed:sample.ok,retained:!sample.ok&&weight>0};
  };
}
export function variants(values){
  const out={};
  for(const style of ['instant','fade','hold']){
    const step=bridge(style);
    out[style]=values.map((sample,i)=>step(i/60,sample).cm);
  }
  return out;
}
