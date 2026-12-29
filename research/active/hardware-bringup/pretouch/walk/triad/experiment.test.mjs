import test from 'node:test';
import assert from 'node:assert/strict';
import {prepare,simulate} from '../engine.mjs';
import {scenes} from './scenes.mjs';
import {path,evaluate} from './experiment.mjs';
import {tasks,exposures,strategies} from './design.mjs';

test('matched design, no duplicated profiles per unit',()=>{
  let units=0,n=0,rows=0;
  for(const u of tasks(scenes)){
    const all=new Set();
    units++;
    for(const c of exposures(u)){
      n++;
      for(const strategy of strategies(u,c)){
        const key=JSON.stringify([c,strategy]);
        assert(!all.has(key));
        all.add(key);
        rows++;
      }
    }
    assert.equal(all.size,u.kind==='main'?104:12);
  }
  assert.deepEqual([units,n,rows],[896,47616,81408]);
});

test('baseline timelines agree with walk/v2: motion, board, paired clear paths and delivery cutoff',()=>{
  for(const id of [12,13,34,35,40,41,50,51,60,61])for(const mount of ['chest','dual']){
    const u={id,seed:109,rho:.38,ambient:10,kind:'main'};
    const a={pitch:9,mount,res:8,split:0,mode:'fixed',lattice:32};
    const run=prepare(scenes[id].spec);
    run.objects[0].rho=u.rho;
    run.poses=run.poses.filter(p=>p.s<=400+1e-8);
    Object.assign(run.cfg,{mount,pitch:a.pitch,seed:u.seed,ambient:u.ambient});
    const v=simulate(run,{until:'contact'}).result;
    const row=evaluate(u,a).find(r=>r.model==='memory');
    assert.equal(path(id).stop,v.stop);
    for(const field of ['outcome','first','related','lead','frames','valid'])
      assert.equal(row[field],v[field],id+' '+mount+' '+field);
  }
});
