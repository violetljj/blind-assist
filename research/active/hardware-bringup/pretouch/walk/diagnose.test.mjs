import {test} from 'node:test';
import assert from 'node:assert/strict';
import {simulate} from './engine.mjs';
import {diagnose} from './diagnose.mjs';
import {probe} from './probe.mjs';

test('a measurement from an earlier frame is traced back to its actual contributing zone',()=>{
  for(const cfg of [{mount:'chest',noise:false},{mount:'dual',seed:41},{mount:'head',physics:false,res:24}]){
    const spec={cfg,until:'contact'},frames=new Map();
    const base=simulate(spec,{onStep({frame}){if(frame)frames.set(frame.t,frame)}});
    const report=diagnose(spec,{hist:true});
    assert.deepEqual(report.result,base.result);
    assert.ok(report.related);
    assert.ok(report.strongest.held>.2);
    for(const v of [...report.alerts,report.strongest,report.related]){
      const view=frames.get(v.captured).views[v.eye];
      assert.equal(view.depth[v.zone],v.axial);
      assert.ok(v.captured<=v.delivered&&v.delivered<=v.t);
      if(view.zones)assert.deepEqual(Array.from(view.zones[v.zone].hist),v.hist);
      else assert.equal(v.hist,undefined);
    }
  }
});
test('empty course and mixed ranges; geometry stays invariant when reflectance changes',()=>{
  const a=probe({rho:.15,hist:true,frames:4}),b=probe({rho:.02,frames:4});
  assert.equal(a.first.ideal,140);assert.equal(b.first.ideal,a.first.ideal);
  assert.equal(a.first.hist.length,120);assert.equal(a.first.subrays,8);
  assert.ok(Math.abs(a.first.axial-140)<1&&Math.abs(b.first.axial-300)<1);
  assert.throws(()=>probe({rho:2}));
  assert.throws(()=>probe({frames:0}));
  const {related,strongest,alerts}=diagnose({scene:7,cfg:{noise:false}});
  assert.equal(related,null);assert.equal(strongest,null);assert.deepEqual(alerts,[]);
});
