import {test} from 'node:test';
import assert from 'node:assert/strict';
import {shoulders} from './shoulders.mjs';
import {course} from './stream.mjs';
import {pointLane,predictor,setting} from './online.mjs';
import {DEPTH} from './choices.mjs';
import {fastPoint} from './ribbon.mjs';
import {schema} from './surfaces.mjs';

test('glancing shoulder study draws 13 of each side and gait, paired by geometry',()=>{
  const {scenes,units}=shoulders();
  assert.equal(scenes.length,104);
  const seen=new Set(),quota={};
  for(let i=0;i<scenes.length;i+=2){
    const {poses,hit}=course(scenes[i]);
    assert.equal(course(scenes[i+1]).hit,null);
    const key=hit.part+'-'+units[i].kind;
    quota[key]=(quota[key]??0)+1;
    const {x,w}=scenes[i].spec.scene[0],entry=26+w/2-Math.abs(x-poses.at(-1).x);
    assert.ok(entry>0&&entry<=4+1e-8);
    assert.deepEqual(units[i+1],{...units[i],id:i+1});
    assert.ok(!seen.has(scenes[i].variant));seen.add(scenes[i].variant);
  }
  assert.deepEqual(quota,{'left-walk':13,'left-rough':13,'right-walk':13,'right-rough':13});
});

test('the additional fast gate depends on the predicted winner, not the actual body hit',()=>{
  const cfg={height:176,speed:120,hold:850,delay:100,mount:'chest'};
  const p={x:0,lean:0,duck:0,t:.1,s:12};
  const model={edge:true,names:schema(true).fields,quality:false,trees:[-10]};
  for(const [x,y,part,direct] of [[25.9,137,'right',true],[-25.9,137,'left',true],
    [9.9,162.5,'head',false],[18.9,119,'chest',false]]){
    const depth=Array(64).fill(0);
    depth[27]=124;
    const f={t:0,points:[[x,y,140]],views:[{s:16,x:0,y:135,cols:8,rows:8,depth,
      fov:45,yaw:0,pitch:0,roll:0}]};
    const point=fastPoint(cfg)(p,f);
    assert.equal(point.part,part);
    assert.equal(pointLane(cfg,DEPTH).begin(p,f),null);
    const params={...setting(cfg,false),shoulders:true};
    const early=pointLane(cfg,params).begin(p,f);
    assert.equal(!!early,direct);
    for(const fit of [null,model]){
      const events=[];
      const out=predictor(cfg,fit,{shoulders:true,publish:(v,lane)=>events.push({v,lane})})(p,f);
      if(direct){
        assert.deepEqual(out,point);
        assert.deepEqual(events,[{v:point,lane:'point'}]);
      }else assert.ok(!events.some(e=>e.lane==='point'));
    }
  }
});

test('a repeated shoulder needs two different packets on the same side and layer',async()=>{
  const {repeatedShoulder}=await import('./online.mjs');
  const step=repeatedShoulder();
  const v=(captured,part='left',z=198)=>({part,captured,source:[-25,136,z]});
  for(let i=0;i<4;i++)assert.equal(step(v(0)),false);
  assert.equal(step(v(.067)),true);
  assert.equal(step(v(.067)),true);
  assert.equal(step(v(.133,'right')),false);
  assert.equal(step(v(.2)),false);
  assert.equal(step(v(.267,'left',255)),false);
  assert.equal(step(v(.467,'left',255)),false);
  assert.equal(step(v(.533,'left',250)),true);
});
