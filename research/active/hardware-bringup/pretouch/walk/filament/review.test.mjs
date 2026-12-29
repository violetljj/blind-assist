import {test} from 'node:test';
import assert from 'node:assert/strict';
import {quality} from './review.mjs';
import {replayMarkers} from './marker.mjs';

test('midpoint and quantized positions use the same camera acceptance mask as the two-dot fit',()=>{
  const orientation={pitch:10,yaw:0,roll:0};
  const packets=[{t:0,arrival:.05,orientation,spots:[[110,121],[210,115]]},
    {t:.1,arrival:.15,orientation,spots:[]}];
  const bus={zero:[],packets};
  const dots=replayMarkers(bus,25),mid=replayMarkers(bus,25,{useYaw:false});
  const valid=v=>v.map(x=>x.ok);
  assert.deepEqual(valid(mid),valid(dots));
  const seen=dots.filter(x=>x.ok).length;
  assert.ok(seen>0&&seen<25);
  const base={n:25,sum:25,seen:25,bad:0,cross:0,sign:0,before:0,available:true};
  const record={dots:{...base,seen,available:false},bin:base,middle:{...base,sum:50}};
  const v=quality([[{quality:record}]]);
  for(const field of ['middle','bin']){
    assert.equal(v[field].available,seen/25);
    assert.equal(v[field].atDeadline.available,0);
  }
  assert.equal(v.middle.average,2);
  assert.equal(record.middle.seen,25);
});
