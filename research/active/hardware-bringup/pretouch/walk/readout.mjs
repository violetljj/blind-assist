// Presentation only. Read delivered measurements, not obstacle geometry, in the
// instrument pane. Truth is shown separately in the replay timeline and map.
import {compare,THRESHOLD} from './bench.mjs';
import {PARTS} from '../model.mjs';

const $=id=>document.getElementById(id);
const put=(id,s)=>$(id).textContent=s;
const names={chest:'胸前',head:'头部',dual:'双肩'};
const ink='#09161b',light='#d4e4e8',muted='#9bb3bd',gridLine='#29404a';
const cyan='#63e3c5',gold='#ffb365',red='#ff776a';
const sec=t=>t.toFixed(2)+' s';
const clamp=(v,max)=>Math.min(max,Math.max(0,v));
const number=n=>n>=100?n.toFixed(0):n.toFixed(1);
const palette=Array.from({length:401},(_,d)=>{
  const t=clamp((d-25)/375,1);
  return 'rgb('+[255-185*t,174+38*t,85+152*t].map(Math.round).join(',')+')';
});
function start(canvas){
  const c=canvas.getContext('2d');
  c.fillStyle=ink;c.fillRect(0,0,canvas.width,canvas.height);
  return c;
}
function line(c,color,x,y,u,v,w=2){
  c.beginPath();c.moveTo(x,y);c.lineTo(u,v);
  c.lineWidth=w;c.strokeStyle=color;c.stroke();
}
function text(c,s,x,y,align='left',color=muted,px=24){
  c.font=px+'px Consolas, "Microsoft YaHei UI", monospace';
  c.textAlign=align;c.fillStyle=color;c.fillText(s,x,y);
}
function strongest(view){
  let best=-Infinity,index=0;
  for(let i=0;i<view.depth.length;i++){
    const zone=view.zones?.[i],d=view.depth[i];
    // Prefer accepted returns. If none exist, inspect the strongest rejected
    // signal. In geometric mode no amplitude exists, so use the nearest sample.
    const score=zone ? (d?1e12:0)+zone.signal : d?-d:-Infinity;
    if(score>best){index=i;best=score}
  }
  return index;
}

function drawGrid(view,index){
  const cv=$('grid'),cols=view?.cols??8,rows=view?.rows??8;
  const step=cv.width/cols,gap=cols===8?4:1;
  cv.style.aspectRatio=cols+'/'+rows;
  if(cv.height!==rows*step)cv.height=rows*step;
  const c=start(cv);
  for(let i=0;i<cols*rows;i++){
    const d=view?.depth[i],x=(i%cols)*step,y=Math.floor(i/cols)*step;
    c.fillStyle=d?palette[clamp(Math.round(d),400)]:'#182a32';
    c.fillRect(x+gap/2,y+gap/2,step-gap,step-gap);
    if(d&&cols===8)text(c,Math.round(d),x+step/2,y+step/2+7,'center','#081717',22);
    if(view&&index===i){
      c.strokeStyle='#fff';c.lineWidth=cols===8?4:2;
      c.strokeRect(x+1,y+1,step-2,step-2);
      if(cols===8){c.strokeStyle='#112229';c.lineWidth=2;c.strokeRect(x+4,y+4,step-8,step-8)}
    }
  }
}

// Plot all raw bins, not just the peak or a smoothed envelope. Geometric mode
// instead shows the selected row of depth readings and never invents counts.
function plot(view,index){
  const cv=$('trace'),c=start(cv),zone=view?.zones?.[index];
  if(!view){text(c,'等待首帧',410,135,'center',muted,30);return}
  const data=zone?zone.hist:view.depth.subarray(index-index%view.cols,index-index%view.cols+view.cols);
  const x0=88,x1=794,base=198,step=(x1-x0)/data.length;
  const max=zone?Math.max(2,2*Math.ceil(Math.max(...data,zone.ambient)/2)):400;
  const y=v=>base-v*166/max;
  for(const f of [0,.5,1]){
    line(c,gridLine,x0,y(f*max),x1,y(f*max));
    text(c,Math.round(f*max),x0-12,y(f*max)+7,'right');
  }
  for(let i=0;i<data.length;i++){
    const selected=zone?Math.abs(i-zone.peak)<=4:i===index%view.cols;
    c.fillStyle=selected?gold:cyan;
    c.fillRect(x0+i*step,y(data[i]),step*(zone ? .88 : .78),base-y(data[i]));
  }
  if(zone){
    c.setLineDash([8,5]);line(c,light,x0,y(zone.ambient),x1,y(zone.ambient));c.setLineDash([]);
    for(const t of [0,10,20,30])
      text(c,t===30?'30 ns':t,x0+t/zone.binNs*step,235,t===30?'right':'center');
  }else{
    for(const k of [0,view.cols/2-1,view.cols-1])text(c,'C'+(k+1),x0+(k+.5)*step,235,k===view.cols-1?'right':'center');
  }
}

function instrument(inspect){
  let eye=0,index=0,auto=true,cfg,frame;
  const canvas=$('grid');
  canvas.tabIndex=0;canvas.style.cursor='crosshair';
  canvas.title='轴向深度（cm），近橙远蓝；深色为缺测。点击或方向键锁定区域。';
  $('details').style.whiteSpace='pre-line';
  const selection=()=>({eye,zone:index});
  const current=()=>frame?.views[eye];
  function redraw(){
    const view=current(),physical=cfg.physics;
    if(view&&auto)index=strongest(view);
    if(view)index=clamp(index,view.depth.length-1);
    const z=view?.zones?.[index],d=view?.depth[index];
    const cols=cfg.res,rows=cols===8?8:cols*2/3;
    $('eye').hidden=cfg.mount!=='dual';$('eye').value=eye;
    $('auto').setAttribute('aria-pressed',String(auto));
    put('auto',physical?'追踪最强区':'追踪最近点');
    $('auto').disabled=!view;
    $('inspect').disabled=!z;
    put('sensorName',names[cfg.mount]+(physical?' dToF':' 几何'));
    put('sample',cols+'×'+rows+(frame?' · '+sec(frame.t):''));
    $('sample').title='分辨率 · 已送达帧的曝光结束时刻';
    put('cell',view?'R'+(Math.floor(index/cols)+1)+' C'+(1+index%cols)+' · '+(z?'斜距':'轴深'):'未送达');
    put('distance',d?number(z?.range??d)+' cm':'—');
    let details='等待首帧';
    if(z){
      const value=d?'轴深 '+number(d)+' cm':z.status==='weak'?'弱回波':'量程外';
      details=value+'\nSNR '+number(z.snr)+'\n净计数 '+number(z.signal);
    }else if(view)details=d?'中心射线\n无光子模型':'未采到回波';
    put('details',details);
    put('chartName',physical?'光子到达直方图':'选中行 · 轴深');
    put('amp',z?(cfg.noise?'计数':'期望')+' / 格':physical?'':'cm');
    const n=view?.depth.reduce((sum,d)=>sum+(d>0),0);
    const note=z?'橙柱为主峰窗口，虚线为背景。':'橙色为选中列，空白为缺测。';
    put('state',view?'有回波 '+n+' / '+view.depth.length+' 区。格值为轴深（cm）。'+note:'未送达的观测不会用于提醒。');
    drawGrid(view,index);plot(view,index);
  }

  $('eye').onchange=()=>{eye=+$('eye').value;redraw()};
  $('auto').onclick=()=>{auto=!auto;redraw()};
  $('inspect').onclick=()=>inspect();
  canvas.onclick=e=>{
    const view=current();if(!view)return;
    const box=canvas.getBoundingClientRect();
    const x=clamp(Math.floor((e.clientX-box.left)/box.width*view.cols),view.cols-1);
    const y=clamp(Math.floor((e.clientY-box.top)/box.height*view.rows),view.rows-1);
    index=y*view.cols+x;auto=false;redraw();
  };
  canvas.onkeydown=e=>{
    const view=current();if(!view)return;
    const {cols,rows}=view;
    const step={ArrowLeft:-1,ArrowRight:1,ArrowUp:-cols,ArrowDown:cols}[e.key];
    if(!step)return;
    e.preventDefault();e.stopPropagation();
    const x=index%cols,y=Math.floor(index/cols);
    index=Math.abs(step)===1?y*cols+clamp(x+step,cols-1):clamp(y+step/cols,rows-1)*cols+x;
    auto=false;redraw();
  };
  $('trace').onmousemove=e=>{
    const hist=current()?.zones?.[index];if(!hist)return;
    const rect=e.currentTarget.getBoundingClientRect();
    const k=Math.floor(((e.clientX-rect.left)*820/rect.width-88)/706*hist.hist.length);
    e.currentTarget.title=k>=0&&k<hist.hist.length?
      (k*hist.binNs).toFixed(2)+'–'+((k+1)*hist.binNs).toFixed(2)+' ns · '+number(hist.hist[k])+' / 格':'';
  };
  return {selection,paint(config,latest){
    if(config===cfg&&latest===frame)return;
    if(cfg?.res!==config.res || cfg?.physics!==config.physics)auto=true;
    if(config.mount!=='dual')eye=0;
    cfg=config;frame=latest;$('trace').title='';
    redraw();
  }};
}

// Left/right scores above and below the baseline. Red ticks are continuous
// contact entries, not decisions inferred from the score.
function strip(state){
  const {history,events,index}=state;
  const cv=$('strip'),c=start(cv),w=cv.width,h=cv.height,mid=h/2;
  const dt=history.at(-1)?.t||1/60;
  const x=t=>w*t/dt;
  for(let t=1;t<dt;t++)line(c,gridLine,x(t),0,x(t),h,1);
  for(const [key,dir] of [['left',-1],['right',1]]){
    const y=v=>mid+dir*(3+v*(mid-6));
    const level=y(THRESHOLD);
    c.setLineDash([4,7]);line(c,'#40545d',0,level,w,level,1);c.setLineDash([]);
    for(let i=0;i<history.length;i++){
      const v=history[i][key];if(!v)continue;
      const a=x(history[i].t),b=x(history[i+1]?.t??dt);
      c.fillStyle=v>=THRESHOLD?gold:cyan;c.fillRect(a,y(0),Math.max(1,b-a+.3),y(v)-y(0));
    }
  }
  line(c,gridLine,0,mid,w,mid);
  for(const h of events)line(c,red,x(h.t),0,x(h.t),cv.height,4);
  const cursor=x(history[index]?.t??0);
  line(c,light,cursor,0,cursor,h,4);
  cv.title='上：左侧压力　下：右侧压力　橙：达到提醒线　红：触点　白：当前时刻';
}

function map(run,report,first){
  const cv=$('path'),c=start(cv),{cfg,poses,objects}=run;
  const x=s=>100+s/cfg.length*2010,y=v=>130+v*.64;
  for(let m=0;m<=cfg.length/100;m++){
    const u=x(m*100);line(c,gridLine,u,30,u,228,1);
    text(c,m+' m',u,264,'center');
  }
  for(const [v,label] of [[-140,'左'],[0,'中'],[140,'右']]){
    line(c,gridLine,100,y(v),2110,y(v));text(c,label,51,y(v)+8,'center');
  }
  c.save();c.beginPath();c.rect(100,25,2010,208);c.clip();
  for(const obj of objects){
    const u=x(obj.s-obj.d/2),v=y(obj.x-obj.w/2),w=x(obj.d)-x(0),h=y(obj.w)-y(0);
    c.fillStyle='#ffad5435';c.fillRect(u,v,w,h);
    c.strokeStyle='#dc9755';c.lineWidth=2;c.strokeRect(u,v,w,h);
  }
  for(const [key,color] of [['chest',light],['head',cyan]]){
    c.beginPath();c.strokeStyle=color;c.lineWidth=key==='head'?5:3;
    for(const p of poses)c.lineTo(x(p.s),y(p.x+(key==='head'?p.lean:0)));
    c.stroke();
  }
  const hit=report.hit;
  if(hit){
    const u=x(hit.t*cfg.speed);
    c.fillStyle='#0611179c';c.fillRect(u,20,2110-u,220);
    line(c,red,u,22,u,248,4);
    c.beginPath();c.arc(x(hit.point[2]),y(hit.point[0]),9,0,Math.PI*2);c.fillStyle=red;c.fill();
  }
  if(first!==null){
    const u=x(cfg.speed*first);
    c.setLineDash([7,5]);line(c,gold,u,20,u,240,4);c.setLineDash([]);
  }
  c.restore();
}

function csv(cfg,report){
  const {hit,threshold,duration,stop,rows}=report;
  const columns=['label','mount','res','physics','noise','frames','valid','ratio','first','lead','requests','seconds','miss'];
  const common={threshold,duration_s:duration,stop_s:stop,contact_part:hit?.part??'',
    speed_cm_s:cfg.speed,height_cm:cfg.height,pitch_deg:cfg.pitch,fov_deg:cfg.fov,
    delay_ms:cfg.delay,hold_ms:cfg.hold,seed:cfg.seed,power_pct:cfg.power,
    exposure_ms:cfg.exposure,ambient:cfg.ambient};
  const lines=[[...columns,...Object.keys(common)].join(',')];
  for(const row of rows)lines.push([...columns.map(k=>row[k]),...Object.values(common)].join(','));
  const url=URL.createObjectURL(new Blob(['\uFEFF'+lines.join('\r\n')],{type:'text/csv;charset=utf-8'}));
  const a=document.createElement('a');a.download='pretouch-walk-'+Date.now()+'.csv';
  a.href=url;a.click();setTimeout(()=>URL.revokeObjectURL(url),30000);
}
function tableView(cfg,objects,poses,apply,report){
  const {hit,rows,stop}=report;
  const run={cfg,objects,poses};
  const contact=hit?PARTS[hit.part]+'首次接触 '+sec(hit.t):'本段未接触';
  put('compareNote',contact+'　/　统计至 '+sec(stop)+'　/　提醒线 '+report.threshold+
    '　　俯视投影：白线为躯干，青线为头部，红点为触点。悬停各行，黄虚线显示首报里程。');
  const draw=r=>map(run,report,r.first);
  draw(rows[0]);$('csv').onclick=()=>csv(cfg,report);
  const body=$('tests');body.replaceChildren();
  body.onmouseleave=()=>draw(rows[0]);
  for(const [i,r] of rows.entries()){
    const {mount,res,noise,physics}=r;
    const tr=body.insertRow();
    const cell=(s,style='')=>{
      const td=tr.insertCell();td.className=style;td.textContent=s;return td;
    };
    const profile=names[mount]+' '+res+'×'+(res===8?8:res*2/3)+(physics?' 物理':' 几何');
    cell(i?r.label:'当前 · '+profile,i?'':'ok');
    cell(r.frames?r.valid+' / '+r.frames+'　'+(r.ratio*100).toFixed(0)+'%':'未送达');
    cell(r.first===null?'未触发':sec(r.first));
    cell(r.miss?'触前未报':r.lead===null?'—':sec(r.lead),r.miss?'bad':'');
    cell(r.requests);cell(sec(r.seconds));
    const button=document.createElement('button');button.textContent='回放 ↗';cell('').append(button);
    button.onclick=()=>apply({...cfg,mount,res,noise,physics},r.first??stop);
    tr.onmouseenter=button.onfocus=()=>draw(r);
  }
  return report;
}
export function createReadout({inspect,apply}){
  return {...instrument(inspect),strip,
    table:(cfg,objects,poses,report)=>tableView(cfg,objects,poses,apply,report??compare(cfg,objects,poses))};
}
