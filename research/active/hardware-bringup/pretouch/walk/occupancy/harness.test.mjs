import test from 'node:test';
import assert from 'node:assert/strict';
import {observe,score} from './harness.mjs';
import {scenes} from '../triad/scenes.mjs';
import {evaluate} from '../triad/experiment.mjs';
import {agree,policies,tasks} from './design.mjs';

test('shared stream reproduces previous primary memory and temporal judgments',()=>{
  for(const id of [0,12,13,24,25,30,31,34,45,46,50,63]){
    const unit={stage:'dev',id,seed:113,ambient:65,rho:.6,error:0};
    const c={pitch:6,mount:'chest',split:0,res:8,mode:'fixed',lattice:32};
    const reference=evaluate({...unit,kind:'main'},c);
    const stream=observe(scenes[id],unit);
    const {memory,refine}=policies();
    for(const r of score(stream,{memory,refine})){
      const old=reference.find(x=>x.model===r.name);
      for(const field of ['frames','valid','stop','outcome','lead','first','related','peak','earlyPeak'])
        assert.equal(r[field],old[field],field+' '+id);
    }
    assert.equal('seed' in stream.calibration,false);
    for(const {p,f} of stream.ticks)if(f){
      assert.ok(Object.isFrozen(p)&&Object.isFrozen(f.views[0].depth));
      assert.ok(!('zones' in f.views[0]));
      assert.ok(f.t+.1<=p.t+1e-8);
    }
  }
});

test('ordered designs are complete; no duplicate conditions',()=>{
  for(const [stage,size,n] of [['dev',768,36],['check',6912,10]]){
    const units=[...tasks(stage)];
    assert.equal(new Set(units.map(v=>JSON.stringify(v))).size,size);
    assert.equal(Object.keys(policies(stage==='dev'?null:'p0')).length,n);
  }
});

test('wrong object first does not count; sustained interval must start on time',()=>{
  const target=[0,170,230],side=[40,170,230];
  const obs={scene:{positive:true},stop:1.6,hit:{part:'head',id:'target'},
    boxes:[{x:0,id:'target'},{x:40,id:'other'}].map(b=>({...b,y:170,s:230,w:6,h:4,d:4})),
    ticks:Array.from({length:16},(_,i)=>({p:{t:i/10},f:{t:i/10,points:[target,side]}}))};
  const fake=(a,b)=>()=>p=>({left:p.t<b ? .58 : 0,right:0,source:p.t<a?side:target,captured:p.t});
  const [early,late,other]=score(obs,{early:fake(.8,1.1),late:fake(.9,1.3),other:fake(2,1.3)});
  assert.equal(early.firstId,'other');
  assert.equal(early.related,.8);
  assert.equal(early.outcome,'timely');
  assert.ok(Math.abs(early.held-.3)<1e-8);
  assert.equal(late.outcome,'late');
  assert.equal(late.held,0);
  assert.equal(other.outcome,'unmatched');
  assert.throws(()=>score(obs,{fake:()=>()=>({left:.7,right:0,source:target,captured:2})}));
});

test('consensus needs consistent longitudinal support and returns a real voter',()=>{
  const a={source:[0,140,212],left:0,right:.7};
  const b={source:[6,144,201],left:0,right:.6};
  const c={source:[0,140,250],left:1,right:0};
  assert.equal(agree([a,b,c]),b);
  assert.equal(agree([a,c]).source,null);
});
