// Compare the online adapter with the published-to-judge trace, not just
// final episode counts. Absolute positions are added *after* the decision.
import assert from 'node:assert/strict';
import {assistance} from './channel.mjs';
import {one,protocol} from './scores.mjs';
import {course} from './wires.mjs';
import {playback} from './judge.mjs';
import {validate} from './shoot.mjs';
import {gait} from './gait.mjs';
import {marker} from './marker.mjs';

export function parity(entry,i,opt,model,withHead=false){
  const trace=new Map();
  const tag=withHead?'joint':'port';
  const design=protocol(tag,opt);
  const scene=entry.scenes[i],record=entry.records[i],unit=entry.unit;
  const {poses,cfg}=course(scene),shifts=playback(scene,record,opt).origins;
  const cm=withHead?marker(gait(poses,unit.moveSeed,unit.gait),unit.auxSeed,
    {name:'normal',unit:{...unit,offset:unit.offset+validate(opt).pitch-6}}):null;
  one(entry,i,{opt,model,design},(view,name,e)=>{
    if(!trace.has(name))trace.set(name,[]);
    trace.get(name).push(e);
  });
  let checks=0,added=0;
  for(const [mode,suffix] of [['distance','D'],['band','window.centre'],['star','star.centre']]){
    const name=withHead?'dots'+(mode==='distance'?'':'~'+suffix):suffix;
    const ticks=trace.get(name);
    assert.equal(ticks.length,poses.length);
    const read=assistance({height:cfg.height,timing:opt,mode},model);
    let step=0;
    for(const [j,{t}] of poses.entries()){
      let packet=null;
      const next=record.frames[step];
      if(next&&next.raw.t+.033<=t+1e-8){
        const {t,depth,band:counts,ambient}=next.raw;
        packet={t,depth,...next.measured,...(mode==='distance'?{}:{counts,ambient})};
        step++;
      }
      const {answer:a,base,added:extra,health}=read(t,packet,cm?cm[j].cm:0);
      assert.notEqual(health,'gap');
      if(Math.max(base.left,base.right)>=.45)assert.equal(a,base);
      const {risk,captured,part,source}=ticks[j];
      assert.equal(Math.max(a.left,a.right),risk);
      assert.equal(a.captured,captured);
      assert.equal(a.part,part);
      if(a.source){
        assert.ok(captured+.033<=t+1e-8);
        assert.deepEqual(a.source.map((x,k)=>x+shifts.get(captured)[k]),source);
      }else assert.equal(a.source,source);
      checks++;added+=+extra;
    }
  }
  return {checks,added};
}
