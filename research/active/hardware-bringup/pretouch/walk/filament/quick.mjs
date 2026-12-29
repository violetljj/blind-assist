// Compact table from scored blocks; no optics, fitting or cached JSON summaries.
// The full audit (verify.mjs) separately checks capture and source integrity.
import {join} from 'node:path';
import assert from 'node:assert/strict';
import {load,total,compare} from './report.mjs';
import {open,read} from '../sweep/pool.mjs';
import {quality} from './review.mjs';

const arc='main-all-far.arc.tile',wire='main-wire-far.audit.tile';
const only=(rows,group)=>rows.filter(p=>p[0].group===group);
const d='main/D',win='main/window.centre',star='main/star.centre';
export function quick(root){
  const summary=[];
  function line(label,a,key,n,extra={}){
    const stats=total(a,key);
    assert.equal(stats.n,n,label+' sample count');
    const {timely,fp,lost,first,held,both}=stats;
    const row={label,n,timely,fp,lost,first,held,both,...extra};
    summary.push(row);
    return row;
  }
  const fetch=(id,tag='port')=>load(root,id,tag).rows;
  const initial=only(fetch('main-all-far.base.tile'),'rod');
  const recorded=fetch(arc),bars=only(recorded,'rod'),mix=only(recorded,'mix');
  line('细杆 +6° 15 Hz',initial,d,1152);
  const standard=line('细杆 +10° 10 Hz',bars,d,1152);
  const enhanced=line('细杆 + 回波',bars,win,1152);
  line('细杆 + 回波 高背景',bars.filter(a=>a[0].ambient===40),win,384);
  line('混合 +10° 10 Hz',mix,d,1152);
  line('混合 + 回波',mix,win,1152);
  const wires=fetch(wire);
  line('圆线',wires,d,864);
  line('圆线 + 回波',wires,win,864);
  line('圆线 + 多方向',wires,star,864);
  line('5 mm + 多方向',wires.filter(a=>a[0].h===.5),star,216);
  const edge=only(fetch(arc,'vision'),'edge'),info=quality(edge);
  for(const name of ['zero','fused','room','mixed','backlit']){
    const key=name==='zero'?win:'main/'+name+'~window.centre';
    line('擦边 + 回波 '+name,edge,key,576,{maeCm:+info[name].average.toFixed(2)});
  }
  const dir=join(root,'measured',arc);
  const {manifest,run}=open(dir);
  assert.equal(manifest.meta.source,open(join(root,'records',arc),false).run.digest);
  const records=Array.from({length:run.count},(_,i)=>read(dir,i)).flat();
  const compact=only(records,'rod');
  const same=compare(bars,win,compact,'wide/allPlus',0);
  for(const name of ['timely','fp','lost','first','held','both','seconds','nuisance'])
    assert.equal(same.a[name],same.b[name]);
  assert.equal(same.common.lost+same.common.rescue+same.common.earlier+same.common.later,0);
  const count=(mode,name)=>compact.reduce((n,[r])=>n+r.views[mode].strict[name],0);
  // first and held are independent counts. Only strictFirst requires
  // an uninterrupted, timely and correct first request of at least .2 s.
  standard.strictFirst=count('wide','all');
  enhanced.strictFirst=count('wide','allPlus');
  for(const k of ['all','allPlus']){
    line('细杆 66 ms '+k,compact,'trim/'+k,1152,{strictFirst:count('trim',k)});
  }
  for(const mode of ['trim','room']){
    line('擦边 66 ms '+mode,only(records,'edge'),mode+'/allPlus',576);
  }
  const r=compare(bars,d,bars,win,0);
  return {summary,common:r.common};
}
if(import.meta.main){
  const [root,option]=process.argv.slice(2);
  if(!root||option&&option!=='--json')throw Error('Expected <root> [--json]');
  const r=quick(root);
  if(option)console.log(JSON.stringify(r));
  else{
    console.table(r.summary);
    console.log('仅两法都报对的细暗杆，时间单位为秒',r.common);
  }
}
