import {createSensor,rig} from './sense.mjs';
import {createToF} from './tof.mjs';

const cmNs=299792458e-7/2; // one-way centimetres per round-trip ns
const base={front:140,h:5,offset:0,rho:15,ambient:12,exposure:15,power:100};
const presets=[
  ['同区双峰',{},'试着降低近杆的反射率。障碍没动，主峰却可能从近处跳到远墙。'],
  ['暗杆亮墙',{rho:2},'中心射线打到了杆，但只取最强峰的测距器可能选中远墙。'],
  ['擦过中心',{rho:80,offset:36},'杆偏离测区中心。中心射线可能只见墙，分区内其他射线仍能收到杆的强回波。'],
  ['两峰合并',{front:285,h:10,rho:70},'近杆与墙仅差 15 cm。两团返回脉冲重叠，得到的距离可能落在物体之间。'],
  ['强背景',{ambient:100,exposure:2},'短曝光下，选区可能因信号过弱而无读数。试着把曝光从 2 ms 拉长到 15 ms。']
];
const knobs=[
  ['front','近杆前表面',40,290,'cm'],
  ['h','杆的竖向厚度',1,28,'cm'],
  ['offset','竖直偏移',-100,100,'% 区高'],
  ['rho','近杆反射率',1,95,'%'],
  ['ambient','背景计数¹',0,100,''],
  ['exposure','曝光时间',2,40,'ms'],
  ['power','相对发射功率',10,200,'%']
];
const origin={t:0,s:0,x:0,lean:0,duck:0};
const step=2*Math.tan(Math.PI/8)/8;
function makeStation(p,noise,seed=17) {
  const cfg={height:176,mount:'chest',res:8,pitch:0,fov:45,noise,seed,
    ambient:p.ambient,exposure:p.exposure,power:p.power};
  const [c]=rig(cfg,origin);
  const rise=step*p.front*(.5+p.offset/100);
  const objects=[
    {x:0,y:c.y+rise,s:c.s+p.front+1,w:90,h:p.h,d:2,rho:p.rho/100},
    {x:0,y:c.y,s:c.s+301,w:600,h:600,d:2,rho:.65}
  ];
  const photonFrame=createToF(cfg,objects,rig);
  const ideal=createSensor({...cfg,noise:false},objects)(origin,0).views[0];
  return index=>({view:photonFrame(origin,index).views[0],ideal,rise});
}

// Visualise the angular footprint of the stationary lab rod, independently
// of photon counts. This overlay is not used for estimating a return.
function footprint(p,z,rise) {
  const col=z%8,row=Math.floor(z/8);
  const ray=(i,j)=>{
    const dx=(col+i-4)*step,dy=(4-row-j)*step;
    let from=p.front,until=Math.min(p.front+2,45/Math.abs(dx));
    if(!dy)return from<=until && Math.abs(rise)<=p.h/2;
    const a=(rise-p.h/2)/dy,b=(rise+p.h/2)/dy;
    return Math.max(from,Math.min(a,b))<=Math.min(until,Math.max(a,b));
  };
  const cells=Array.from({length:16},(_,i)=>ray((i%4+.5)/4,(Math.floor(i/4)+.5)/4));
  return {cells,count:cells.filter(Boolean).length,centre:ray(.5,.5)};
}


function station(p,noise,index){return makeStation(p,noise)(index)}
export {base,knobs,presets,station,footprint,cmNs,makeStation};
