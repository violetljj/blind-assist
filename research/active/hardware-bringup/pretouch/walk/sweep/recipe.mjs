// A coarse search, open development only. The physical fit and tuning
// geometries are disjoint. Older occupancy examples are never the exam.
function parameters(prefix){
  const config={};
  for(const guard of ['locked','core','aux'])for(const horizon of [.98,1.15,1.32])
    for(const cut of [.35,.5,.65,.75,.85,.92,.97])
      config[[prefix,guard,Math.round(horizon*100),Math.round(cut*100)].join('-')]={guard,horizon,cut};
  return config;
}
const baselines=['p1','vote','lanes','none','all','one'];
export function recipe(name,stage){
  if(name==='screen'&&['lab','legacy'].includes(stage)){
    return {view:'standard',base:baselines,branches:[
      {name:'depth',config:parameters('d')},{name:'quality',config:parameters('q')}
    ]};
  }
  if(name==='pose-pilot'&&stage==='lab'){
    return {view:'attitudes',base:['p1','lanes'],branches:[
      {name:'depth',config:{depth:{guard:'core',horizon:1.15,cut:.65}}},
      {name:'quality',config:{quality:{guard:'core',horizon:1.15,cut:.65}}}
    ]};
  }
  if(name==='mount-pilot'&&stage==='lab'){
    return {...recipe('pose-pilot',stage),view:['imu','yaw','tilt','panel','drift','fused','skew']};
  }
  if(name==='echo-pilot'&&stage==='twins'){
    return {...recipe('pose-pilot','lab'),view:'echo'};
  }
  throw Error('Unknown recipe / dataset combination: '+name+'/'+stage);
}
