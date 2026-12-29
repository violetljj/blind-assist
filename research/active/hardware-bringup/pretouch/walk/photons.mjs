// The snapshot always uses the received frame; a separate synthetic optical
// bench keeps the user's walking route, pose, detector and RNG untouched.
import {base,knobs,presets,station,footprint,cmNs} from './station.mjs';
const status=z=>({ok:'已测得',weak:'信号弱',outside:'量程外'}[z.status]??'未测得');
const fmt=d=>d?d.toFixed(1)+' cm':'—';
const position=(v,i)=>(Math.floor(i/v.cols)+1)+' 行 '+(i%v.cols+1)+' 列';



function exportZone(name,z,params){
  const rows=[['bin','start_ns','end_ns','center_range_cm','count','ambient_per_bin',
    'main_peak_bin','estimated_range_cm','snr','status',...Object.keys(params)].join(',')];
  z.hist.forEach((n,i)=>rows.push([i,i*z.binNs,(i+1)*z.binNs,(i+.5)*z.binNs*cmNs,n,
    z.ambient,z.peak,z.range||'',z.snr,z.status,...Object.values(params)].join(',')));
  const a=document.createElement('a');
  const url=URL.createObjectURL(new Blob([rows.join('\r\n')],{type:'text/csv;charset=utf-8'}));
  a.href=url;a.download='pretouch-'+name+'-'+Date.now()+'.csv';a.click();
  setTimeout(()=>URL.revokeObjectURL(url),30000);
}

// Fixed viewBox with the full acquisition gate; only the count scale varies.
function histogram(el,z,small=false){
  const w=small?710:650,h=small?108:235;
  const l=48,r=w-12,b=h-24,t=small?13:23;
  const n=z.hist.length,max=Math.max(4,...z.hist,z.ambient);
  const unit=10**Math.floor(Math.log10(max/4));
  const high=4*Math.ceil(max/4/unit)*unit;
  const X=k=>l+(r-l)*k/n,Y=v=>b-(b-t)*v/high;
  let svg='<svg viewBox="0 0 '+w+' '+h+'" role="img" aria-label="回波计数，横轴为往返纳秒，纵轴为每时间格计数">';
  const line=(x,y,x2,y2,style='')=>'<path d="M'+x+' '+y+'L'+x2+' '+y2+'" '+style+'/>';
  const text=(x,y,str,a='end')=>'<text x="'+x+'" y="'+y+'" text-anchor="'+a+'">'+str+'</text>';
  for(let j=0;j<=4;j+=small?2:1){
    const a=high*j/4,v=Y(a);
    svg+=line(l,v,r,v)+text(l-7,v+4,a);
  }
  for(let k=0;k<=n;k+=20)svg+=text(X(k),h-5,k*z.binNs,'middle');
  for(let k=0;k<n;k++){
    const v=Y(z.hist[k]),picked=Math.abs(k-z.peak)<=4;
    svg+='<rect x="'+(X(k)+.4)+'" y="'+v+'" width="'+((r-l)/n-.8)+'" height="'+(b-v)+'" fill="'+(picked?'#ffb568':'#5fd9be')+'"/>';
  }
  svg+=line(l,Y(z.ambient),r,Y(z.ambient),'class="ph-base"');
  svg+='<line class="ph-cursor" x1="0" y1="'+t+'" x2="0" y2="'+b+'" visibility="hidden"/></svg><output hidden></output>';
  el.innerHTML=svg;
  const out=el.querySelector('output'),cursor=el.querySelector('line');
  el.onpointermove=e=>{
    const rect=el.querySelector('svg').getBoundingClientRect();
    const x=(e.clientX-rect.left)*w/rect.width;
    const i=Math.max(0,Math.min(n-1,Math.floor(n*(x-l)/(r-l))));
    cursor.setAttribute('visibility','visible');
    for(const key of ['x1','x2'])cursor.setAttribute(key,X(i+.5));
    out.hidden=false;
    out.textContent=(i*z.binNs).toFixed(2)+'–'+((i+1)*z.binNs).toFixed(2)+' ns · '+
      z.hist[i].toFixed(Number.isInteger(z.hist[i])?0:1)+' 次 · '+((i+.5)*z.binNs*cmNs).toFixed(1)+' cm';
    out.style.left=Math.max(0,Math.min(el.clientWidth-out.offsetWidth,(x/w)*rect.width-out.offsetWidth/2))+'px';
  };
  el.onpointerleave=()=>{out.hidden=true;cursor.setAttribute('visibility','hidden')};
}

const markup=`
<div class="ph-card ph-live">
  <div>
    <div class="ph-kicker">01　穿行快照</div>
    <h3 id="ph-source"></h3>
    <p id="ph-when"></p>
  </div>
  <div class="ph-plot" id="ph-current"></div>
  <div class="ph-snapshot">
    <div><small>光轴深度</small><strong id="ph-distance">—</strong><p id="ph-live-snr"></p></div>
    <button id="ph-save-live" disabled>快照 CSV ↓</button>
  </div>
</div>
<div class="ph-top">
  <div><div class="ph-kicker">02　独立光学台</div><h2>一根细杆，一面远墙</h2></div>
  <div id="ph-presets"></div>
</div>
<div class="ph-work">
  <div class="ph-card ph-experiment">
    <div class="ph-row">
      <div><h3>固定机位　/　8 × 8 dToF</h3><p>视场 45°，墙距 300 cm，墙反射率 65%。调近杆距离时保持杆中心投影高度。</p></div>
      <div class="ph-actions"><button id="ph-repeat">再曝光一次</button><button id="ph-save">选区 CSV ↓</button></div>
    </div>
    <div class="ph-panels">
      <div>
        <div class="ph-row"><b>返回深度</b><small>光轴 · cm</small></div>
        <div id="ph-grid" aria-label="选择测区"></div>
        <div class="ph-row ph-scale"><span>近</span><i></i><span>远</span><span>— 缺测</span></div>
      </div>
      <div>
        <div class="ph-row"><b id="ph-zone"></b><small id="ph-shot"></small></div>
        <div class="ph-plot" id="ph-hist"></div>
        <div class="ph-row ph-key"><span><i></i>计数 / 格</span><span><i></i>主峰窗口</span><span><i></i>背景</span><small>往返时间 · ns</small></div>
        <div class="ph-stats">
          <div><small>几何中心射线</small><strong id="ph-ideal"></strong></div>
          <div><small>dToF 光轴深度</small><strong id="ph-read"></strong></div>
          <div><small>信噪比 · 线性</small><strong id="ph-snr"></strong></div>
        </div>
      </div>
    </div>
    <div class="ph-inspect">
      <div id="ph-sub"></div>
      <div><b id="ph-count"></b><p id="ph-explain"></p></div>
      <button id="ph-home">回到杆区</button>
    </div>
  </div>
  <div class="ph-card ph-adjust">
    <div class="ph-row"><h3>控制变量</h3><label class="ph-check"><input type="checkbox" id="ph-noise" checked>计数扰动</label></div>
    <div id="ph-knobs"></div>
    <p>¹ 每 15 ms、每测区、每个 0.25 ns 时间格；另有暗计数。关闭扰动看期望值。偏移以第 4 行中心为零，向上为正。</p>
  </div>
</div>
<div class="ph-foot"><p>光子计数为模型合成，不对应具体器件。直方图每格 0.25 ns，横轴为往返时间；悬停查看单格及对应斜距。图上深度按中心方向换算为光轴距离。两图纵轴独立缩放。</p></div>`;

export function setupPhotons(section){
  section.innerHTML=markup;
  const get=id=>section.querySelector('#ph-'+id);
  const put=(id,val)=>{get(id).textContent=val};
  let values={...base},zone=28,index=0,preset=0,custom=false;
  const cells=Array.from({length:64},(_,i)=>{
    const b=document.createElement('button');b.type='button';
    b.onclick=()=>{zone=i;refresh()};
    get('grid').append(b);return b;
  });
  const sliders=knobs.map(([key,title,min,max,unit])=>{
    const label=document.createElement('label');
    label.innerHTML='<span>'+title+'<output></output></span><input type="range" min="'+min+'" max="'+max+'" id="ph-'+key+'" aria-label="'+title+'">';
    const slider=label.querySelector('input');
    const update=()=>{
      slider.value=values[key];
      label.querySelector('output').textContent=(key==='offset'&&values[key]>0?'+':'')+values[key]+' '+unit;
    };
    slider.oninput=()=>{values[key]=+slider.value;custom=true;update();refresh()};
    get('knobs').append(label);return update;
  });
  const tabs=presets.map(([name,overrides],i)=>{
    const b=document.createElement('button');b.textContent=name;
    b.onclick=()=>{
      values={...base,...overrides};preset=i;custom=false;zone=28;index=0;
      get('noise').checked=true;sliders.forEach(update=>update());refresh();
    };
    get('presets').append(b);return b;
  });
  function refresh(){
    const noise=get('noise').checked;
    const {view,ideal,rise}=station(values,noise,index);
    const z=view.zones[zone],fp=footprint(values,zone,rise);
    tabs.forEach((b,i)=>b.setAttribute('aria-pressed',!custom&&preset===i));
    cells.forEach((b,i)=>{
      const d=view.depth[i];
      b.textContent=d?Math.round(d):'—';
      b.setAttribute('aria-pressed',i===zone);
      b.setAttribute('aria-label',position(view,i)+' · '+(d?fmt(d):'缺测'));
      b.style.backgroundColor=d?'color-mix(in srgb,#69e3c5 '+Math.min(100,Math.max(0,(315-d)/2.5))+'%,#203a51)':'#0a141c';
      b.style.color=d&&d<195?'#071d22':'#d0dce4';
    });
    put('zone',position(view,zone)+' · 回波直方图');
    put('shot',noise?'曝光 #'+(index+1):'期望计数');
    put('ideal',fmt(ideal.depth[zone]));put('read',fmt(view.depth[zone]));
    put('snr',z.snr.toFixed(1)+' · '+status(z));
    put('count','16 条子射线中，'+fp.count+' 条碰到近杆。中心射线指向'+(fp.centre?'杆':'墙')+'。');
    put('explain',zone!==28?'已切换测区。对比其他格，或点「回到杆区」重看 4 行 5 列。':custom?
      '每个测区只输出一个主峰的深度。子射线命中按几何算，不等价于能收到有效光子。':presets[preset][2]);
    get('sub').innerHTML=fp.cells.map(hit=>'<i class="'+(hit?'ph-near':'')+'"></i>').join('');
    get('home').disabled=zone===28;
    get('repeat').disabled=!noise;
    histogram(get('hist'),z);
    get('save').onclick=()=>exportZone('bench',z,{zone_index:zone,front_cm:values.front,
      thickness_cm:values.h,vertical_offset_percent:values.offset,reflectance_percent:values.rho,
      ambient_15ms:values.ambient,exposure_ms:values.exposure,power_percent:values.power,
      seed:17,exposure_index:index,noise:+noise,geometric_cm:ideal.depth[zone],axial_cm:view.depth[zone]||''});
  }
  get('home').onclick=()=>{zone=28;refresh()};
  get('repeat').onclick=()=>{index++;refresh()};
  get('noise').onchange=refresh;
  sliders.forEach(update=>update());refresh();

  return function snapshot(cfg,objects,pose,frame,eye,zone){
    const view=frame?.views[eye]??frame?.views[0];
    const which=frame?.views.indexOf(view);
    const label=cfg.mount==='dual'?(which===1?'右肩':'左肩'):cfg.mount==='head'?'头部':'胸前';
    const k=view&&Number.isInteger(zone)&&zone>=0&&zone<view.depth.length?zone:0;
    const z=view?.zones?.[k],plot=get('current'),save=get('save-live');
    put('source',view?label+' · '+position(view,k):'等待首帧');
    put('when',view?'采样时刻 '+frame.t.toFixed(3)+' s · '+view.cols+' × '+view.rows:'尚无到达的观测');
    put('distance',fmt(view?.depth[k]));
    put('live-snr',z?'信噪比 '+z.snr.toFixed(1)+' · '+status(z):'');
    save.disabled=!z;
    if(!z){
      plot.onpointermove=plot.onpointerleave=save.onclick=null;
      plot.textContent=view?'几何射线不产生光子直方图，请在穿行页切换到 8 × 8 dToF。':'快照只显示已经送达的曝光，不会预读未来帧。';
      return;
    }
    histogram(plot,z,true);
    put('when',frame.t.toFixed(3)+' s · 计数 / 格 · 往返 ns');
    save.onclick=()=>exportZone('snapshot',z,{camera:cfg.mount,eye_index:which,zone_index:k,
      hfov_deg:view.fov,pitch_deg:view.pitch,origin_x_cm:view.x,origin_y_cm:view.y,origin_s_cm:view.s,
      capture_s:frame.t,axial_cm:view.depth[k]||'',ambient_15ms:cfg.ambient,exposure_ms:cfg.exposure,
      power_percent:cfg.power,seed:cfg.seed,noise:+cfg.noise});
  };
}
