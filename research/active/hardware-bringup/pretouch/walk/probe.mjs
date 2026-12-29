// Static optical unit experiments without rendering, walking or files.
// Run directly with JSON Lines on stdin; import probe() for large sweeps.
import {pathToFileURL} from 'node:url';
import {createInterface} from 'node:readline';
import {base,knobs,makeStation,footprint} from './station.mjs';
export function probe(input={}){
  const {seed=17,frames=1,zone=28,noise=true,hist=false,...values}=input;
  const bounded=(v,m)=>Number.isSafeInteger(v)&&v>=0&&v<=m;
  if(!bounded(seed,2147483647)||!bounded(frames,1_000_000)||!frames||!bounded(zone,63)||
     typeof noise!=='boolean'||typeof hist!=='boolean')throw Error('Invalid seed/frames/zone/noise/hist');
  for(const k of Object.keys(values))if(!Object.hasOwn(base,k))throw Error('Unknown station key '+k);
  // The browser uses percentages. The API uses a 0–1 reflectance, like the engine.
  const params={...base,...values,rho:100*(values.rho??base.rho/100)};
  for(const [k,,lo,hi] of knobs)if(!Number.isFinite(params[k])||params[k]<lo||params[k]>hi)
    throw Error('Station parameter out of range: '+k);
  const sample=makeStation(params,noise,seed);
  let rod=0,wall=0,weak=0,outside=0,mean=0,m2=0,n=0,first;
  for(let i=0;i<frames;i++){
    const {view,ideal,rise}=sample(i);
    const z=view.zones[zone],cm=view.depth[zone];
    if(!i)first={zone,subrays:footprint(params,zone,rise).count,ideal:ideal.depth[zone],
      axial:cm||null,range:z.range||null,status:z.status,snr:z.snr,
      ...(hist?{binNs:z.binNs,peak:z.peak,hist:Array.from(z.hist)}:{})};
    if(!cm){if(z.status==='outside')outside++;else weak++;continue}
    if(cm<(params.front+300)/2)rod++;else wall++;
    const diff=cm-mean;
    mean+=diff/(++n);m2+=diff*(cm-mean);
  }
  return {first,frames,valid:n,nearHalf:rod,farHalf:wall,weak,outside,
    meanAxial:n?mean:null,sdAxial:n?Math.sqrt(m2/n):null};
}
if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href){
  for await(const line of createInterface({input:process.stdin,crlfDelay:Infinity})){
    try{console.log(JSON.stringify(probe(JSON.parse(line))))}
    catch(e){console.log(JSON.stringify({error:e.message}));process.exitCode=1}
  }
}
