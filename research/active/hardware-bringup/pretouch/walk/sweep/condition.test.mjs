import {test} from 'node:test';
import assert from 'node:assert/strict';
import {fresh} from '../occupancy/fresh.mjs';
import {capture} from './stream.mjs';
import {profiles,slotLag} from './acquisition.mjs';
import {condition} from './condition.mjs';
import {replay} from './evaluate.mjs';

const scene=fresh[17],unit={id:17,kind:'rough',wearSeed:33,offset:2,rho:.18,ambient:4,seed:17};

test('four slots are deskewed using past frames without advancing delivery',()=>{
  const record=capture(scene,unit,true,profiles.four);
  const packets=m=>replay(scene,record,m,true).ticks.filter(t=>t.f);
  const a=packets('fixed:both/straight@33'),b=packets('fixed:both/straight@33+sync');
  let n=0;
  for(const [i,{p,f}] of a.entries()){
    const g=b[i].f;
    assert.equal(p.t,b[i].p.t);
    assert.deepEqual(g.views[0].depth,f.views[0].depth);
    assert.deepEqual(g.views[0].secondary,f.views[0].secondary);
    if(!i){assert.deepEqual(f,g);continue}
    let j=0;
    for(const depth of [f.views[0].depth,f.views[0].secondary])if(depth){
      for(let k=0;k<64;k++)if(depth[k]){
        const dt=slotLag(profiles.four.slots[k],12)+.006;
        const [x,y,s]=f.points[j],[u,v,z]=g.points[j++];
        assert.ok(Math.abs(x-u)+Math.abs(y-v)<1e-7);
        assert.ok(Math.abs(s-z-dt*scene.spec.cfg.speed)<1e-7);n++;
      }
    }
    assert.equal(j,g.points.length);
  }
  assert.ok(n>4);
});

test('gain errors never perturb timing or distances; angle-only contamination never moves the base',()=>{
  const record=capture(scene,unit,true,profiles.short);
  const get=(m,q=true)=>replay(scene,record,m,q).ticks.filter(t=>t.f);
  const a=get('body'),b=get('body+gain'),c=get('imu');
  assert.deepEqual(get('body+harsh',false),get('body',false));
  assert.notDeepEqual(a,b);
  for(const [i,{p,f}] of a.entries()){
    assert.equal(p.t,b[i].p.t);
    assert.deepEqual(f.points,b[i].f.points);
    for(const k of ['x','y','s'])assert.equal(f.views[0][k],c[i].f.views[0][k]);
  }
  assert.throws(()=>condition(null,null,['mid','sync']));
});
