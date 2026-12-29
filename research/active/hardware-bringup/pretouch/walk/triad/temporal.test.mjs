import test from 'node:test';
import assert from 'node:assert/strict';
import {RATE} from '../../model.mjs';
import {defaults,origin} from '../run.mjs';
import {createFeedback,rig} from '../sense.mjs';
import {createToF} from '../tof.mjs';
import {temporal} from './temporal.mjs';

const cfg={...defaults,pitch:0,speed:150,delay:0,noise:false};
const pose=i=>({...origin(),t:i/RATE,s:i*cfg.speed/RATE});
const step=2*Math.tan(Math.PI/8)/8;
function glint(i,x=19,y=19,s=216){
  const [v]=rig(cfg,pose(i));
  const depth=new Float32Array(64),points=[];
  if(x!==null){
    const d=s-v.s,w=d*step;
    const col=Math.floor(x/w),row=Math.floor(y/w);
    depth[(3-row)*8+4+col]=d;
    points.push([v.x+w*(col+.5),v.y+w*(row+.5),s]);
  }
  return {t:i/RATE,views:[{...v,depth}],points};
}

test('confirmation and refinement use the same two distinct captures out of three',()=>{
  for(const mode of ['confirm','refine']){
    const f=temporal(cfg,mode);
    assert.deepEqual(f(pose(0),glint(0)).update,[]);
    assert.deepEqual(f(pose(1),glint(0)).update,[]); // duplicate
    assert.deepEqual(f(pose(1),glint(2)).update,[]); // future
    assert.deepEqual(f(pose(1),glint(1,null)).update,[]);
    assert.equal(f(pose(2),glint(2)).update.length,1);
    assert.deepEqual(f(pose(2.25),null).update,[]);
    assert.equal(f(pose(30),null).source,null);
    assert.deepEqual(f(pose(30),glint(30,19,19,516)).update,[]);
  }
});

test('confirm passes raw centres; refine tracks a sub-zone target crossing both boundaries',()=>{
  for(const sign of [1,-1]){
    const confirm=temporal(cfg,'confirm'),refine=temporal(cfg,'refine');
    const a=glint(0,sign*19,sign*19),b=glint(2,sign*19,sign*19);
    const copy=structuredClone([a,b]);
    confirm(pose(0),a);refine(pose(0),a);
    const raw=confirm(pose(2),b),fine=refine(pose(2),b);
    const score=createFeedback(cfg,false)(pose(2),b);
    assert.deepEqual(raw,{...score,update:b.points});
    const [x,y,s]=fine.update[0];
    assert.ok(Math.abs(x-sign*19)<1&&Math.abs(y-135-sign*19)<1);
    assert.ok(Math.abs(raw.update[0][0]-sign*19)>8);
    assert.equal(s,216);
    assert.deepEqual([a,b],copy);
  }
});

test('distinct depths, disjoint footprints and long gaps cannot confirm each other',()=>{
  for(const b of [glint(1,19,19,236),glint(1,-32,19),glint(3)]){
    const f=temporal(cfg,'refine');
    f(pose(0),glint(0));
    assert.deepEqual(f(pose(b.t*RATE),b).update,[]);
  }
});

test('nonzero pitch uses capture calibration, not a later delivery pose',()=>{
  const tilted={...cfg,pitch:6,delay:100};
  const f=temporal(tilted,'refine');
  const a=tilted.pitch*Math.PI/180,c=Math.cos(a),s=Math.sin(a);
  function sample(i,col,row){
    const [v]=rig(tilted,pose(i));
    const depth=new Float32Array(64),up=(3.5-row)*step;
    const d=depth[8*row+col]=(216-v.s)/(c-s*up);
    const points=[[(col-3.5)*step*d,v.y+d*(c*up+s),216]];
    return {t:i/RATE,views:[{...v,depth}],points};
  }
  f(pose(1.5),sample(0,4,3));
  const [[x,y,surface]]=f(pose(3.5),sample(2,5,2)).update;
  assert.ok(Math.abs(x-19)<1.5&&Math.abs(y-175)<1.5);
  assert.equal(surface,216);
});

test('interior of a flat wall is not a localized feature',()=>{
  const f=temporal(cfg,'refine');
  for(let i=0;i<2;i++){
    const [v]=rig(cfg,pose(i)),d=216-v.s,w=d*step;
    const depth=new Float32Array(64).fill(d);
    const points=Array.from(depth.keys(),k=>[(k%8-3.5)*w,v.y+(3.5-Math.floor(k/8))*w,216]);
    const out=f(pose(i),{t:i/RATE,views:[{...v,depth}],points});
    assert.deepEqual(out.update,i?points:[]);
  }
});

test('new constraints may revise private history, not published feedback',()=>{
  const f=temporal(cfg,'refine');
  f(pose(0),glint(0,10,19));
  const previous=f(pose(1),glint(1,10,19));
  const copy=structuredClone(previous);
  assert.ok(previous.source);
  f(pose(2),glint(2,10,19));
  assert.deepEqual(previous,copy);
});

test('synthetic dToF thin bar: same admissions, lower vertical centre error',t=>{
  const bar={x:0,y:162,s:217,w:120,h:2,d:2};
  const sense=createToF(cfg,[bar],rig);
  const a=temporal(cfg,'confirm'),b=temporal(cfg,'refine');
  let n=0,raw=0,fine=0;
  for(let i=0;i<=15;i++){
    const p=pose(i),frame=sense(p,i);
    const x=a(p,frame).update,y=b(p,frame).update;
    assert.equal(x.length,y.length);
    for(let j=0;j<x.length;j++){
      assert.equal(x[j][2],y[j][2]);
      raw+=Math.abs(x[j][1]-bar.y);
      fine+=Math.abs(y[j][1]-bar.y);
      n++;
    }
  }
  t.diagnostic('local fixture: '+JSON.stringify({n,confirm:raw/n,refine:fine/n}));
  assert.ok(n>0&&fine<raw);
});
