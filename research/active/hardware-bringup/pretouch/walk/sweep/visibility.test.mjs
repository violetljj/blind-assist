import {test} from 'node:test';
import assert from 'node:assert/strict';
import {createOptical} from './optical.mjs';
import {capture,course} from './stream.mjs';
import {inertialTrack} from './imu.mjs';
import {tracer,diagnose,exposure} from './visibility.mjs';

const origin={x:0,y:0,s:0,pitch:0,yaw:0,roll:0,t:0};
const empty=()=>({depth:new Float32Array(64)});
const wall=(s,id='target')=>({id,x:0,y:0,s:s+1,w:450,h:450,d:2,rho:.8});

test('legal target ray, near blind occlusion and tie order are distinct',()=>{
  const view=objects=>tracer(objects)(empty(),[origin]);
  const target=wall(150);
  assert.equal(view([{...target,w:.2,h:.2}]),'noRay'); // between all 32×32 samples
  assert.equal(view([wall(10)]),'noRay');
  assert.equal(view([wall(401)]),'noRay');
  assert.equal(view([target,{...wall(8,'other'),rho:0}]),'occluded');
  assert.equal(view([wall(150,'other'),target]),'occluded');
  assert.equal(view([target,wall(150,'other')]),'visibleNoReturn');
  assert.equal(view([target,{...wall(80,'other'),w:15}]),'visibleNoReturn');
});

test('match an actual sub-ray slant in the same cell, not axial depth or a nearby cell',()=>{
  const tan=Math.tan(Math.PI/8),s=200,u=31/32*tan;
  const box={...wall(s),x:-s*u,y:s*u,w:.2,h:.2};
  const trace=tracer([box]),raw={...empty(),secondary:new Float32Array(64)};
  const dist=s*Math.hypot(1,u,u),ax=1/Math.hypot(1,7/8*tan,7/8*tan);
  raw.depth[1]=dist*ax;raw.depth[0]=dist;
  assert.equal(trace(raw,[origin]),'visibleNoReturn');
  raw.secondary[0]=(dist-5.99)*ax;
  assert.equal(trace(raw,[origin]),'secondaryOnly');
  raw.depth[0]=(dist+6.01)*ax;
  assert.equal(trace(raw,[origin]),'secondaryOnly');
  raw.depth[0]=dist*ax;
  assert.equal(trace(raw,[origin]),'primary');
  assert.equal(trace(raw,[{...origin,yaw:90}]),'noRay');
  assert.equal(trace(raw,[{...origin,yaw:90},origin]),'primary');
});

// Independent reference: changing only target albedo changes a noiseless
// histogram iff the optical model saw that target. Remove the blocker and
// repeat to distinguish a fully shadowed target from no sample. All target
// distances in this fixture fall strictly inside the legal detection range.
test('angular culling and visibility agree with the optical impulse response',()=>{
  const seen=new Set();
  for(let i=0;i<24;i++){
    const target={...wall(186),x:(i%8-3)*24,y:23,w:11,h:7};
    const blocker={...wall(93,'other'),x:0,y:11,w:[30,400,2][i%3],h:27};
    const c={...origin,pitch:8,yaw:7*Math.sin(i),roll:8*Math.cos(i)};
    const samples=[c,{...c,x:1.3,yaw:c.yaw-.8},{...c,x:2.1,pitch:c.pitch+.4}];
    function sees(extras){
      const hist=rho=>createOptical({keepZones:true},[{...target,rho},...extras])(c,0,samples).zones;
      const a=hist(.85),b=hist(0);
      return a.some((z,k)=>z.hist.some((count,j)=>count!==b[k].hist[j]));
    }
    const expect=sees([blocker])?'visibleNoReturn':sees([])?'occluded':'noRay';
    assert.equal(tracer([target,blocker])(empty(),samples),expect);
    seen.add(expect);
  }
  assert.equal(seen.size,3);
});

function item(positive=true,dual=true){
  const unit={id:positive?0:1,kind:'rough',offset:-1.5,wearSeed:103,seed:17,rho:.56,ambient:8};
  const scene={id:unit.id,family:'fixture',positive,spec:{
    cfg:{delay:101,exposure:32},motion:[{s:0,x:11,duck:5},{s:46,x:-5,duck:2}],
    scene:[{id:'target',name:'test',x:0,y:positive?156:203,s:195,w:212,h:14,d:8,rho:.56}]
  }};
  return {scene,record:capture(scene,unit,dual)};
}

test('reconstructed exposure poses reproduce raw frames during body and mount movement',()=>{
  const {scene,record:{frames,unit:u}}=item(),path=course(scene);
  const wear=inertialTrack(u.kind,u.wearSeed,u.offset);
  const read=createOptical({...path.cfg,seed:u.seed,ambient:u.ambient,quality:true,dual:true},path.boxes);
  assert.ok(frames.length>10);
  for(const [i,{raw,actual}] of frames.entries()){
    const samples=exposure(path,wear,i);
    assert.equal(samples.length,i?3:1);
    assert.deepEqual(read(actual,i,samples),raw);
  }
});

test('prefix equality includes every delivered sample, excluding a frame still between ticks',()=>{
  const a=item(),b=item(false),path=course(a.scene);
  // Deadline .174 s: frame 1 ready at .16767 s, delivered at .18333 s.
  const run=t=>diagnose(a,b,true,{...path,hit:{id:'target',t:t+.8}});
  const f=b.record.frames;
  f[0].raw=structuredClone(a.record.frames[0].raw);
  f[1].raw.depth[0]=999;
  assert.equal(run(.10).frames,0);
  assert.equal(run(.174).frames,1);
  assert.equal(run(.174).sameAll,true);
  assert.equal(run(11/60).frames,2);
  assert.equal(run(11/60).sameDepth,false);
  f[0].raw.secondary[0]+=1;
  assert.equal(run(.174).sameDepthSignal,true);
  assert.equal(run(.174).sameDualDepth,false);
  assert.equal(run(.174).sameAll,false);
  f[0].raw.signal[0]+=1;
  assert.equal(run(.174).sameDepth,true);
  assert.equal(run(.174).sameDepthSignal,false);
  const x=item(true,false),y=item(false,false);
  assert.equal(diagnose(x,y,false).sameDualDepth,null);
  y.record.unit.seed++;
  assert.throws(()=>diagnose(x,y,false),/Unmatched pair/);
});
