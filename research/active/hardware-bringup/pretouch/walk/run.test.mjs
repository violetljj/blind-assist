import {test} from 'node:test';
import assert from 'node:assert/strict';
import {VERSION,defaults,limits,sizes,origin,validateRun,reference,logPath} from './run.mjs';
import {courses} from './course.mjs';

function sample(){
  return {version:VERSION,cfg:{...defaults},objects:structuredClone(courses[0].objects),
    poses:[origin()]};
}

test('round-trip only validated inputs, with default reflectance and no annotations',()=>{
  const raw=sample();
  raw.cursor=18;raw.winner='discard';raw.poses[0].feedback={left:1};
  raw.objects[0].hidden=true;raw.cfg.debug='unknown';
  const clean=validateRun(raw);
  assert.deepEqual(clean,{version:VERSION,cfg:defaults,poses:[origin()],
    objects:courses[0].objects.map(o=>({...o,rho:.5}))});
  raw.cfg.height=180;raw.objects[0].name='changed';raw.poses[0].x=10;
  assert.equal(clean.cfg.height,176);assert.equal(clean.objects[0].name,'右侧悬杆');
  assert.equal(clean.poses[0].x,0);
  assert.deepEqual(validateRun({...sample(),objects:[]}).objects,[]);
});

test('reject invalid config, mixed sensor modes and incorrect version',()=>{
  for(const value of [null,{},[],{...sample(),version:'pretouch-1.0'}]){
    assert.throws(()=>validateRun(value));
  }
  const r=sample();
  for(const bad of [{physics:1},{noise:'false'},{mount:'other'},{res:32},{res:24},{res:48}]){
    assert.throws(()=>validateRun({...r,cfg:{...r.cfg,...bad}}));
  }
  for(const [k,[min,max]] of Object.entries(limits))for(const value of [min-1,max+1,min+.5,null]){
    assert.throws(()=>validateRun({...r,cfg:{...r.cfg,[k]:value}}));
  }
  for(const mount of ['head','dual','chest'])for(const res of [8,24,48]){
    const cfg={...r.cfg,physics:false,mount,res};
    assert.deepEqual(validateRun({...r,cfg}).cfg,cfg);
  }
});

test('object bounds, distinct IDs and limited count',()=>{
  const r=sample(),base=r.objects[0];
  const valid=Array.from({length:20},(_,i)=>({...base,id:'O_-'+i,rho:.01}));
  assert.deepEqual(validateRun({...r,objects:valid}).objects,valid);
  for(const objs of [[...valid,base],[base,base],[null],null]){
    assert.throws(()=>validateRun({...r,objects:objs}));
  }
  const bad=[{id:'x.1'},{id:''},{name:' '},{name:'x'.repeat(41)},{rho:null},{h:1.1}];
  for(const [k,[min,max]] of Object.entries(sizes))bad.push({[k]:min-.01},{[k]:max+.01});
  for(const invalid of bad)assert.throws(()=>validateRun({...r,objects:[{...base,...invalid}]}));
});

test('reject impossible movement and extra terminal samples; accept short prefixes',()=>{
  const r=sample(),poses=reference(r.cfg,true),p=poses[1];
  for(const invalid of [{t:1},{s:0},{x:5},{lean:-1},{duck:2},{duck:-1},{s:NaN}]){
    assert.throws(()=>validateRun({...r,poses:[origin(),{...p,...invalid}]}));
  }
  for(const bad of [[],[p],[origin(),null],[...poses,poses.at(-1)]]){
    assert.throws(()=>validateRun({...r,poses:bad}));
  }
  const prefix=poses.slice(0,172);
  assert.deepEqual(validateRun({...r,poses:prefix}).poses,prefix);
  assert.ok(poses.at(-1).t-poses.at(-2).t<1/60);
  assert.deepEqual(validateRun({...r,poses}).poses,poses);
});

test('straight, guided and return runs retain all event times after JSON round-trip',()=>{
  const r=sample();
  for(const speed of [50,110,180])for(const demo of [false,true,'return']){
    const cfg={...r.cfg,speed};
    const poses=reference(cfg,demo);
    const objects=courses[demo==='return'?1:0].objects;
    const decoded=validateRun(JSON.parse(JSON.stringify({...r,cfg,objects,poses})));
    assert.deepEqual(decoded.poses,poses);
    const log=logPath(cfg,objects);
    const all=poses.flatMap(p=>log.add(p));
    assert.deepEqual(log.events,all);
    const replay=logPath(decoded.cfg,decoded.objects);
    decoded.poses.forEach(p=>replay.add(p));
    assert.deepEqual(replay.events,all);
    if(demo==='return'){
      assert.deepEqual(all.map(e=>[e.id,e.part]),[['o2','head']]);
    }else if(demo)assert.deepEqual(all,[]);
    else assert.deepEqual(all.map(e=>e.part),['head','left','chest','head','right','chest']);
  }
});

test('continuous overlap is counted once; after separation the same pair can re-enter',()=>{
  const box=courses[1].objects[1],log=logPath(defaults,[box]);
  const add=(s,lean)=>log.add({...origin(),t:s/110,s,lean});
  assert.equal(add(680,0).length,1);
  assert.equal(add(700,0).length,0);
  assert.equal(add(750,-12).length,0);
  assert.equal(add(800,0).length,1);
  assert.equal(add(815,0).length,0);
  assert.deepEqual(log.events.map(h=>h.id),['o2','o2']);
  assert.ok(log.events[1].t>750/110&&log.events[1].t<800/110);
});
