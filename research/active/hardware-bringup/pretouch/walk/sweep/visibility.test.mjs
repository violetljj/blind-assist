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

test('sub-grid changes which very thin targets are sampled, not the 8×8 cell calibration',()=>{
  const raw=empty(),s=180,tan=Math.tan(Math.PI/8);
  for(const sub of [4,8,12,16]){
    // Upper right corner's outermost sample in both dimensions.
    const u=tan*(1-1/(8*sub));
    const box={...wall(s),x:s*u,y:s*u,w:.01,h:.01,d:.01,s:s+.005};
    raw.depth[7]=s*Math.hypot(1,u,u)/Math.hypot(1,7/8*tan,7/8*tan);
    assert.equal(tracer([box],{sub})(raw,[origin]),'primary');
    if(sub!==4)assert.equal(tracer([box])(raw,[origin]),'noRay');
    assert.equal(tracer([box,wall(8,'near')],{sub})(raw,[origin]),'occluded');
  }
  assert.throws(()=>tracer([wall(s)],{sub:7}),/sub-grid/);
  assert.throws(()=>tracer([wall(s)],{slots:Array(64).fill(4)}),/slots/);
});

test('slot midpoints interpolate the body, freeze before startup and only illuminate their assigned cells',()=>{
  const cfg={height:176,exposure:32},poses=Array.from({length:5},(_,i)=>
    ({t:i/60,x:i*100/60,s:0,duck:0}));
  const wear={at(t){
    assert.ok(t>=0,'pre-start poses must be stationary');
    return {dx:0,dy:0,ds:0,pitch:0,roll:0,yaw:0};
  }};
  const slots=Array.from({length:64},(_,z)=>z%4);
  const profile={sub:8,exposure:15,slots};
  const startup=exposure({cfg,poses},wear,0,profile);
  assert.equal(startup.length,12);
  assert.ok(startup.every(c=>c.t<0&&c.x===0&&c.y===135&&c.s===16));
  const samples=exposure({cfg,poses},wear,1,profile);
  assert.equal(samples.length,12);
  for(const [i,c] of samples.entries()){
    const slot=Math.floor(i/3),expected=1/15-(3-slot)*.016-[.0125,.0075,.0025][i%3];
    assert.equal(c.slot,slot);
    assert.ok(Math.abs(c.t-expected)<1e-12);
    assert.ok(Math.abs(c.x-100*expected)<1e-10);
  }
  // A pin-sized target exists on exactly the middle sub-ray sample in slot 0.
  const z=36,s=176,u=4.5/32*Math.tan(Math.PI/8);
  const target={...wall(s),x:samples[1].x+s*u,y:135-s*u,w:.01,h:.01,d:.01,s:16+s+.005};
  const raw=empty();
  raw.depth[z]=s*Math.hypot(1,u,u)/Math.hypot(1,Math.tan(Math.PI/8)/8,Math.tan(Math.PI/8)/8);
  assert.equal(tracer([target],profile)(raw,samples),'primary');
  const other={...profile,slots:slots.with(z,3)};
  assert.equal(tracer([target],other)(raw,samples),'noRay');
  assert.throws(()=>tracer([target],profile)(raw,[origin]),/Missing exposure slot/);
  const single=exposure({cfg,poses},wear,1,{slots:null,exposure:15});
  assert.equal(single.length,3);
  assert.ok(Math.abs(single[1].t-samples[10].t)<1e-12);
  assert.equal(cfg.exposure,32);
});

test('profile delay filters existing captures without shifting exposures or editing the path',()=>{
  const a=item(),b=item(false),path=course(a.scene);
  const track={...path,hit:{id:'target',t:.8+.174}};
  const run=delay=>diagnose(a,b,true,track,{sub:12,delay,exposure:12,slots:Array(64).fill(2)});
  assert.equal(run(0).frames,3);
  assert.equal(run(100).frames,2);
  assert.equal(run(101).frames,1);
  assert.equal(run(180).frames,0);
  assert.equal(path.cfg.delay,101);
  assert.equal(path.cfg.exposure,32);
  assert.deepEqual(diagnose(a,b,true,track),diagnose(a,b,true,track,
    {sub:4,slots:null,exposure:32,delay:101}));
});

test('a contact-time visibility diagnostic can only extend the deadline prefix',()=>{
  const a=item(),b=item(false);
  const timely=diagnose(a,b,true),full=diagnose(a,b,true,course(a.scene),{},0);
  assert.ok(full.frames>timely.frames);
  assert.equal(full.frames,a.record.frames.length);
  assert.throws(()=>diagnose(a,b,true,course(a.scene),{},-.1),/deadline/);
});
