// Causal, independent fixtures only. No scene grid or study results imported.
import {test} from 'node:test';
import assert from 'node:assert/strict';
import {defaults} from '../run.mjs';
import {createPipeline,THRESHOLD} from '../bench.mjs';
import {createFeedback,rig} from '../sense.mjs';
import {packet as deliver} from './harness.mjs';
import {points} from './points.mjs';
import {patch} from './patch.mjs';
import {volume} from './volume.mjs';
import {contour} from './contour.mjs';

const methods=[
  ['memory',c=>createFeedback(c,false)],
  ['point gate',c=>points(c,{duration:200,padding:2,advance:1.15})],
  ['patch',patch],['patch points',c=>patch(c,'points')],
  ['volume',volume],['flat',c=>volume(c,'flat')],
  ['contour',contour],['raw',c=>contour(c,'raw')]
];
const eps=1e-8;
const max=v=>Math.max(v.left,v.right);
function seal(obj,...keys){
  for(const key of keys)Object.defineProperty(obj,key,{
    get(){throw Error('online access to forbidden field '+key)}
  });
  return Object.freeze(obj);
}
const c=seal({height:173,speed:106,hold:850,delay:100,pitch:6,fov:45,res:8,mount:'chest'},
  'objects','scene','id','positive','hit','rho','seed','ambient','poses','family');

function pose(i,x=0,stop=Infinity){
  return seal({t:i/60,x,s:c.speed*Math.min(i,stop)/60,lean:0,duck:0},'hit','events','target');
}

// Give a time stamp but trap even a read of the payload.
const rejected=t=>seal({t},'points','views','zones');
function packet(frame){
  const views=frame.views.map(({zones,...view})=>seal(view,'zones','hist'));
  return seal({t:frame.t,points:Object.freeze(frame.points.map(p=>Object.freeze(p))),
    views:Object.freeze(views)},'zones','labels','objects','hit','target','positive');
}
function blank(p){
  const view={...rig(c,p)[0],depth:new Float32Array(64)};
  return packet({t:p.t,views:[view],points:[]});
}

function check(v,p,returns){
  for(const level of [v.left,v.right])
    assert.ok(Number.isFinite(level)&&level>=0&&level<=1,'invalid side pressure');
  if(max(v)>0)assert.ok(v.source,'nonzero pressure needs measured support');
  if(!v.source)return;
  assert.equal(v.source.length,3);
  assert.ok(v.source.every(Number.isFinite));
  assert.ok(returns.has(v.captured),'support time not among delivered nonempty exposures');
  assert.ok(v.captured+c.delay/1000<=p.t+eps,'used exposure too early');
  // Geometry may move a return within a zone or combine adjacent returns.
  // A broad S tolerance does not require a particular estimator on this fixture.
  assert.ok(returns.get(v.captured).some(q=>Math.abs(q[2]-v.source[2])<20),
    'source at a depth absent from its credited exposure');
}

// Two staggered opaque faces, one thin and dim. Physical shutter and the
// ordinary delay queue stay outside the policies. Suppress selected exposures
// or replace them by explicit empty measurements (these are not equivalent).
function packets(sign=1){
  const read=createPipeline({...defaults,...c,noise:false},[
    {x:sign*7,y:149,s:179,w:29,h:39,d:6,rho:.47},
    {x:sign*-24,y:159,s:247,w:37,h:4,d:6,rho:.09}
  ],false);
  return Array.from({length:109},(_,i)=>{
    const p=pose(i,sign*Math.min(i/12,4));
    let {frame}=read(p);
    if(frame){
      const k=(i-6)/4;
      if(k===1||k===7||k===10)frame=null;
      else if(k===11||k===15)frame=blank(pose(i-6,sign*Math.min((i-6)/12,4)));
      else frame=packet(frame);
    }
    return {p,frame};
  });
}
const stream=packets(),reflected=packets(-1);

for(const [name,make] of methods){
  test('integrity '+name+': same delayed stream, no hidden inputs or retroactive edits',()=>{
    const clean=make(c),guarded=make(c),returns=new Map(),snapshots=[],depths=[];
    let previous=null,alerts=0;
    for(const [i,{p,frame}] of stream.entries()){
      if(frame){
        previous=frame.t;
        if(frame.points.length)returns.set(frame.t,frame.points);
        const {depth}=frame.views[0];
        depths.push([depth,depth.slice()]); // typed array contents cannot be frozen
      }
      // Interleave fresh instances to expose mutable cross-run scratch state.
      const ref=clean(p,frame);
      const badTime=i%2||previous===null?p.t+.1:previous;
      const out=guarded(p,frame??rejected(badTime));
      assert.deepEqual(out,ref,'future or duplicate packet changed a decision');
      check(out,p,returns);
      if(max(out)>=THRESHOLD)alerts++;
      snapshots.push([out,structuredClone(out)],[ref,structuredClone(ref)]);
    }
    assert.ok(alerts>0,'fixture never exercised the active state');
    for(const [after,before] of [...snapshots,...depths])assert.deepEqual(after,before);
  });

  test('integrity '+name+': empty start and long outage never sustain a ghost',()=>{
    // Stop translating before the obstacle so passage cannot mask stale memory.
    for(const withEmpty of [false,true]){
      const run=make(c),empty=make(c),returns=new Map();
      let active=false;
      for(let i=0;i<214;i++){
        const p=pose(i,Math.min(i/12,4),58);
        const lost=withEmpty&&i>=6&&(i-6)%4===0?blank(pose(i-6,Math.min((i-6)/12,4),58)):null;
        const frame=i<=58?stream[i].frame:lost;
        const a=empty(p,lost);
        assert.equal(max(a),0);
        assert.equal(a.source,null);
        if(frame?.points.length)returns.set(frame.t,frame.points);
        const b=run(p,frame);
        check(b,p,returns);
        if(i<=58&&max(b)>=THRESHOLD)active=true;
        if(i>58+120){
          assert.equal(max(b),0,'pressure survived two seconds without a return');
          assert.equal(b.source,null);
        }
      }
      assert.ok(active,'lost-stream check needs an initial alert');
    }
  });

  test('integrity '+name+': paired horizontal reflection (diagnostic only)',t=>{
    const a=make(c),b=make(c);
    let peak=0,flips=0;
    for(const [i,{p,frame}] of stream.entries()){
      const twin=reflected[i];
      if(frame){
        const x=frame.views[0].depth,y=twin.frame.views[0].depth;
        for(let z=0;z<64;z++)assert.ok(Math.abs(x[z]-y[z^7])<1e-3);
      }
      const u=a(p,frame),v=b(twin.p,twin.frame);
      peak=Math.max(peak,Math.abs(u.left-v.right),Math.abs(u.right-v.left));
      if((max(u)>=THRESHOLD)!==(max(v)>=THRESHOLD))flips++;
    }
    t.diagnostic(name+' mirror: max side error '+peak.toFixed(5)+', decision flips '+flips+'/'+stream.length);
  });
}

test('integrity packet: tilt error preserves measured cells, reprojection uses nominal lens',()=>{
  for(const error of [-2,2]){
    const read=createPipeline({...defaults,...c,pitch:c.pitch+error,noise:false},
      [{x:5,y:156,s:174,w:78,h:61,d:10,rho:.54}],false);
    let raw;
    for(let i=0;i<=6;i++)raw=read(pose(i,3)).frame;
    const f=deliver(raw,c.pitch),v=f.views[0];
    assert.ok(Object.isFrozen(f)&&Object.isFrozen(v)&&Object.isFrozen(v.depth));
    assert.equal(v.pitch,c.pitch);
    assert.equal(f.t,0);
    assert.equal('zones' in v,false);
    assert.deepEqual(Array.from(v.depth),Array.from(raw.views[0].depth));
    const angle=c.pitch*Math.PI/180,step=2*Math.tan(c.fov*Math.PI/360)/8;
    let n=0;
    for(const [k,d] of v.depth.entries())if(d){
      const dx=(k%8-3.5)*step,dy=(3.5-Math.floor(k/8))*step;
      const expected=[3+dx*d,c.height-41+(dy*Math.cos(angle)+Math.sin(angle))*d,
        16+(Math.cos(angle)-dy*Math.sin(angle))*d];
      const q=f.points[n++];
      assert.ok(Object.isFrozen(q));
      for(const [j,x] of q.entries())assert.ok(Math.abs(x-expected[j])<1e-4);
    }
    assert.ok(n>=6&&n===f.points.length);
  }
});
