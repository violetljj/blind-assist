import {test} from 'node:test';
import assert from 'node:assert/strict';
import {session,instrument} from './instrument.mjs';
import {schema} from '../sweep/surfaces.mjs';
import {rectify} from './lens.mjs';
import {fixture} from './marker-camera.mjs';
const model={names:schema().fields,trees:[0]};
const packet=()=>({t:0,pitch:10,yaw:0,roll:0,depth:Array(64).fill(125)});
const start={height:174};
test('no window and no camera input leaves the same decisions as the distance stream',()=>{
  const a=instrument(start,model),b=instrument({...start,layout:'range'},model);
  for(let i=0;i<30;i++){
    const row={t:i/60};
    if(i%6===4)row.tof={...packet(),t:(i-4)/60};
    const x=a(row),y=b(row);
    assert.equal(x.available,false);
    assert.deepEqual(x.answer,y.answer);
  }
});
test('missing fields, invalid compact regions and metadata halt a stream',()=>{
  const feed=session(model);
  assert.throws(()=>feed({t:0}));
  assert.throws(()=>feed({start,seed:3}));
  for(const bad of [{hit:true},{t:0,tof:{...packet(),seed:3}},
    {t:0,tof:{...packet(),counts:[1],ambient:5}},{t:0,camera:{}}]){
    assert.ok(feed({start}).ready);
    assert.throws(()=>feed(bad));
    assert.throws(()=>feed({t:0}),/first/);
  }
  const read=instrument({...start,head:'spots'},model);
  assert.throws(()=>read({t:0,camera:{t:0,arrival:.1,spots:[]}}));
});
test('calibrated principal point survives finite and angular lens projections',()=>{
  for(const fish of [false,true]){
    const f=240,r=.3,t=fish?Math.atan(r):r,width=480;
    const q=rectify([160+t*f*320/width,120],{fish,focal:f,width});
    assert.ok(Math.abs(q[0]-160-r*fixture.f)<1e-8);
    assert.equal(q[1],120);
  }
});
