// A coarse search, open development only. The physical fit and tuning
// geometries are disjoint. Older occupancy examples are never the exam.
import {panel,attitudes,limited,expected,anchorViews,activePanel,
  speedViews,wearable,primary,deployViews} from './choices.mjs';
import {routes,clockRoutes,variants} from './dispatch.mjs';
import {adapters} from './hints.mjs';

function parameters(prefix){
  const config={};
  for(const guard of ['locked','core','aux'])for(const horizon of [.98,1.15,1.32])
    for(const cut of [.35,.5,.65,.75,.85,.92,.97])
      config[[prefix,guard,Math.round(horizon*100),Math.round(cut*100)].join('-')]={guard,horizon,cut};
  return config;
}
const baselines=['p1','vote','lanes','none','all','one'];
export function recipe(name,stage){
  if(name==='fixture'&&stage==='field'){
    const variants=['body','bodyOpen',...['bodyPanel','bodyCrooked','bodyGuard','bodySkew']
      .flatMap(prefix=>[0,50,100].map(p=>prefix+p))];
    return {view:variants.map(mode=>primary.replace('body/',mode+'/')),base:[],branches:[
      {name:'geometry',group:'online',config:{R:{}}},
      {name:'db',group:'online',sha:expected.db,config:{liveD:{}}}]};
  }
  if(name==='hints'&&['field','head'].includes(stage)){
    const extra=stage==='field'?{armD:{shoulders:true}}:{regionalD:{regional:true}};
    return {view:[primary,...adapters.map(s=>primary+'+'+s)],base:['p1'],branches:[
      {name:'geometry',group:'online',config:{R:{}}},
      {name:'db',group:'online',sha:expected.db,config:{liveD:{},...extra}},
      {name:'qb',group:'online',sha:expected.qb,config:{regionalQ:{regional:true}}}]};
  }
  if(name==='arm'&&['four','field','shoulder'].includes(stage)){
    return {view:[primary],base:['p1'],branches:[
      {name:'geometry',group:'online',config:{R:{},armR:{shoulders:true}}},
      {name:'db',group:'online',sha:expected.db,config:{liveD:{},armD:{shoulders:true}}},
      {name:'qb',group:'online',sha:expected.qb,config:{
        regionalQ:{regional:true},armQ:{regional:true,shoulders:true}}}]};
  }
  if(name==='deploy'&&['field','head'].includes(stage))
    return wearable(deployViews,stage==='head');
  if(name==='travel'&&['four','headmid','field','head'].includes(stage))
    return wearable(speedViews,stage.startsWith('head'));
  if(name==='anchor'&&['headzero','headmid','headlow','head','glance','field','four'].includes(stage))
    return activePanel(anchorViews);
  if(['exam','stress','twins','field'].includes(stage)){
    if(name==='contest')return panel('standard',true);
    if(name==='wear')return panel(attitudes);
    if(name==='echoes')return panel('returns');
    if(name==='limited')return panel(limited);
  }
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
  if(name==='body-local'&&stage==='lab'){
    return {...recipe('pose-pilot',stage),view:'body'};
  }
  if(name==='border'&&['lab','legacy'].includes(stage)){
    const branches=['depth','de','db','ds','quality','qe','qb','qs'].map(name=>{
      const config={};
      for(const cut of [.52,.58,.64,.70,.76])config[name+'-'+cut]={guard:'core',horizon:1.15,cut};
      return {name,config};
    });
    return {view:'standard',base:['p1','lanes'],branches};
  }
  if(name==='routing'&&['lab','legacy'].includes(stage)){
    const simple={};
    for(const repeats of [1,2,3])for(const margin of [0,.6,1.2])for(const horizon of [.75,.98,1.10]){
      const key=['rule',repeats,margin,horizon].join('-');
      simple[key]={core:3.25,horizon,margin,repeats};
    }
    const learned=['db','qb'].map(name=>{
      const config={};
      for(const horizon of [1.10,1.24])for(const cut of [.63,.70,.77,.84])
        for(const credit of [0,.14,.28])for(const relief of [0,.12]){
          const key=[name,horizon,cut,credit,relief].join('-');
          config[key]={core:3.25,horizon,cut,credit,relief,caution:.08};
        }
      return {name,group:'full',config};
    });
    return {view:'standard',base:['p1','lanes'],branches:[
      {name:'geometry',group:'full',config:simple},...learned]};
  }
  if(name==='physical'&&['twins','dense','fine','four','short','bands'].includes(stage))
    return panel('standard');
  if(name==='active'&&['lab','exam','four'].includes(stage))
    return panel(['imu','body','panel','bodyPanel','fused','bodyShift','bodyGuard','bodySkew',
      'body/straight','bodyPanel/straight','bodyGuard/straight']);
  if(name==='timing'&&['four','short','bands'].includes(stage))
    return panel(['imu/straight','imu/straight+mid','imu/straight+sync',
      'imu/straight@33','imu/straight@33+mid','imu/straight@33+sync','imu/straight@167+sync']);
  if(name==='gains'&&['four','twins','exam'].includes(stage))
    return panel(['imu','imu+gain','imu+harsh','bodyPanel:near60/straight',
      'bodyPanel:near60/straight+gain','bodyPanel:near60/straight+harsh']);
  if(name==='dispatch'&&['lab','four','exam','field','stress'].includes(stage)){
    return {view:stage==='field'?[primary]:stage==='four'?[anchorViews[0]]:'standard',
      base:['p1'],branches:[
        {name:'db',group:'schedule',config:routes('D'),sha:expected.db},
        {name:'qb',group:'schedule',config:routes('Q'),sha:expected.qb}]};
  }
  if(name==='retime'&&['lab','four','exam','field','stress'].includes(stage)){
    return {view:stage==='field'?[primary]:stage==='four'?[anchorViews[0]]:'standard',
      base:['p1'],branches:[
        {name:'db',group:'recheck',config:clockRoutes('D'),sha:expected.db},
        {name:'qb',group:'recheck',config:clockRoutes('Q'),sha:expected.qb}]};
  }
  if(name==='margins'&&['headmid','four'].includes(stage)){
    return {view:[anchorViews[0],anchorViews[1]],base:['p1'],branches:
      ['db','dm','dmini','qb','qm','qmini'].map(name=>({name,group:'guarded',config:variants(name)}))};
  }
  if(name==='layers'&&stage==='field'){
    return {view:[primary],base:['p1','lanes','none','all','one'],branches:[
      {name:'db',group:'online',sha:expected.db,config:{
        liveD:{},noLink:{variant:'none'},allLink:{variant:'all'},oneLayer:{variant:'one'}}}]};
  }
  if(name==='repeat'&&['four','field','shoulder'].includes(stage)){
    return {view:[primary],base:['p1'],branches:[
      {name:'db',group:'online',sha:expected.db,config:{
        liveD:{},armD:{shoulders:true},arm2:{shoulders:'repeat'}}}]};
  }
  throw Error('Unknown recipe / dataset combination: '+name+'/'+stage);
}
