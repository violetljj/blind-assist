import assert from 'node:assert/strict';
import test from 'node:test';
import {schema} from '../sweep/surfaces.mjs';
import {instrument} from '../filament/instrument.mjs';
import {crossed} from './challenge.mjs';
import {corridor} from './corridor.mjs';
import {validate} from '../filament/shoot.mjs';
import {optics} from '../filament/profiles.mjs';
import {stream,session} from './stream.mjs';
import {balance,centre} from './background.mjs';
import {contrast} from './observer.mjs';
import {shiftAt} from './rail.mjs';
import {blend} from './blend.mjs';

const model={names:schema().fields,trees:[0]};
const start={height:174};
const frame=t=>({t,pitch:10,roll:0,yaw:0,depth:Array(64).fill(126)});
const compact=t=>({...frame(t),counts:Array(576).fill(10),ambient:10});

test('missing counts leave the original distance receiver active; empty bands never manufacture hits',()=>{
  const original=instrument({...start,layout:'range'},model),read=stream(start,model);
  for(let i=0;i<48;i++){
    const t=i/60,tof=i%6===4?frame((i-4)/60):null;
    const base=original({t,tof});
    const x=read({t,tof:tof&&i%12===4?compact(tof.t):tof});
    assert.deepEqual(x.answer,base.answer);
    assert.equal(x.available,i%12===4);assert.equal(x.added,false);
  }
});

test('malformed, premature and labelled inputs terminate the session',()=>{
  const feed=session(model);
  for(const row of [{t:0,tof:compact(0)},{t:0,truth:8},{t:0,tof:{...compact(0),counts:[]}},
    {t:0,tof:{...compact(0),ambient:-1}},{t:0,tof:{...compact(0),seed:2}},{t:0,headCm:0}]){
    feed({start});assert.throws(()=>feed(row));assert.throws(()=>feed({t:0}),/start/);
  }
  assert.throws(()=>feed({start:{...start,background:'future'}}));
  assert.throws(()=>feed({start:{...start,head:'outline',zero:[{pixels:[1]}]}}));
  feed({start:{...start,head:'limited'}});
  assert.throws(()=>feed({t:0,camera:{t:0,arrival:.1,orientation:{pitch:10,roll:0,yaw:0},
    pixels:Array(6912).fill(127)}}),/Early/);
});

test('robust scalar estimate rejects sparse bright lobes and validates equivalent counts',()=>{
  const counts=Array(576).fill(60);
  counts.fill(1000,0,84);
  const packet={counts,ambient:57};
  assert.ok(Math.abs(centre(counts,57)-60)<.5);
  assert.equal(balance(packet,'nominal'),packet);
  assert.equal(balance(packet).counts,counts);
  assert.equal(balance({counts,ambient:.4}).ambient,.4);
  assert.equal(centre(Array(576).fill(500),60),60);
  assert.throws(()=>centre([-1],3));assert.throws(()=>centre(Array(576).fill(NaN),3));
});

test('a tip needs a same-frame inward point or a distinct preceding measurement in the centre',()=>{
  const profile=validate(optics('far.arc.tile'));
  const rule=corridor({strong:true}),send=rule.make(profile),p={x:0,s:0,lean:0,rate:120};
  const tick=t=>{
    const depth=Array(64).fill(0);
    send({t,depth,counts:Array(576).fill(2),ambient:2,pose:{s:t*120},attitude:{pitch:10,roll:0,yaw:0}});
    const f={views:[{depth,y:132.5}],points:[]};
    return hits=>rule.filter(p,f,hits);
  };
  const tip={source:[9,160,105]},inside={source:[6,160,105]};
  const first=tick(0);
  assert.deepEqual(first([tip]),[]);
  assert.deepEqual(first([tip]),[]);
  assert.deepEqual(first([inside,tip]),[inside,tip]);
  assert.deepEqual(tick(.1)([tip]),[tip]);
  assert.deepEqual(tick(.2)([tip]),[]);
  tick(.3)([inside]);
  assert.deepEqual(tick(.5)([tip]),[]);
});

test('chest rail is local and moves only in the requested interval',()=>{
  assert.deepEqual(shiftAt({},.3,2).map(Math.abs),[0,0,0]);
  const axis=shiftAt({roll:90},.5,2);
  assert.ok(Math.abs(axis[0])<1e-10&&Math.abs(axis[1]-1)<1e-10);
  assert.ok(Math.abs(shiftAt({},1,-2)[0]+2)<1e-10);
});
test('paired thin leaning geometry preserves contact and every non-target property',()=>{
  const rows=crossed(400189,64,100);
  for(const [i,a] of rows.entries()){
    const [x,y]=a.scenes;
    assert.equal(a.id,i+100);assert.equal(x.id,2*a.id);assert.equal(y.id,2*a.id+1);
    const copy=structuredClone(y.spec);copy.scene[0].x=x.spec.scene[0].x;
    assert.deepEqual(x.spec,copy);
    assert.ok(x.spec.scene[0].h<=4&&x.spec.scene[0].rho<=.12);
  }
});
test('an identical pair has no mean contrast and earns no evidence',()=>{
  assert.deepEqual(contrast([5],[5],[100],[0]),{power:0,pos:0,neg:0});
  const x=contrast([9,2],[3,2],[9,4],[3,4]);
  assert.ok(x.pos>0&&x.neg<0&&x.power===x.pos-x.neg);
});
test('a headband can fill a missing silhouette, never change optical-only output',()=>{
  const tick=blend([]);
  const x=tick(0,null,7);
  assert.equal(x.mixed,7);assert.equal(x.limited,0);assert.equal(x.ok,false);
  assert.throws(()=>tick(.01,null,NaN));
});
