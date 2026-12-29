// Independent synthetic checks. Do not import experimental grids or study outcomes.
import {test} from 'node:test';
import assert from 'node:assert/strict';
import {defaults,origin} from '../run.mjs';
import {createPipeline} from '../bench.mjs';
import {createFeedback,rig} from '../sense.mjs';
import {temporal} from './temporal.mjs';
import {createArray} from './array.mjs';
import {division,makeRig} from './rigs.mjs';

const scene=[
  {x:5,y:146,s:82,w:23,h:13,d:4,rho:.93},
  {x:-8,y:152,s:143,w:124,h:3,d:9,rho:.05},
  {x:0,y:150,s:237,w:242,h:120,d:12,rho:.4}
];
const samples=[origin(),{...origin(),s:.7,x:.4},{...origin(),s:1.4,x:.8}];

// Invert the survival curve on EXPECTED counts before testing re-binning.
// Comparing output ranges, SNR, peak areas or even total recorded counts
// directly would confound angular sampling with nonlinear first-hit losses.
function incident(zone,channels){
  const capacity=channels*4000*defaults.exposure;
  let available=capacity;
  return Float64Array.from(zone.hist,n=>{
    const arrivals=-capacity*Math.log1p(-n/available);
    available-=n;
    return arrivals-zone.ambient;
  });
}

test('audit: conserve incident photons per angular patch AND time bin under motion and pile-up',()=>{
  for(const lattice of [32,64])for(const mode of ['fixed','equal']){
    const fields=[4,8,16].map(res=>{
      const c={...defaults,res,noise:false,pitch:7,ambient:71,power:170};
      const frame=createArray(c,scene,rig,mode,lattice)(samples.at(-1),3,samples);
      const channels=mode==='fixed'?256/res**2:4;
      const scale=mode==='fixed'?1:64/res**2;
      return frame.views[0].zones.map(zone=>incident(zone,channels).map(x=>x*scale));
    });
    let max=0,err=0;
    for(const [k,side] of [4,8].entries()){
      const fine=fields[k+1];
      for(const [i,hist] of fields[k].entries()){
        const j=4*side*Math.floor(i/side)+2*(i%side);
        for(const [b,value] of hist.entries()){
          const sum=fine[j][b]+fine[j+1][b]+fine[j+2*side][b]+fine[j+2*side+1][b];
          max=Math.max(max,value);
          err=Math.max(err,Math.abs(value-sum)/Math.max(100,value));
        }
      }
    }
    assert.ok(max>1000);
    assert.ok(err<1e-5,mode+' '+lattice+' rebin error '+err);
  }
});

test('audit: no repeated dark-noise stream across eyes, zones, frames and seeds within an array',()=>{
  for(const res of [4,8,16]){
    const seen=new Set();
    for(const seed of [1701,1702]){
      const read=createArray({...defaults,res,mount:'dual',seed},[],rig);
      for(const i of [0,1,23]){
        for(const v of read(origin(),i).views)for(const z of v.zones){
          const key=z.hist.join(',');
          assert.ok(!seen.has(key));
          seen.add(key);
        }
      }
    }
    assert.equal(seen.size,12*res**2);
  }
});

function walk(t,sign=1){
  return {t,s:defaults.speed*t,x:sign*2,lean:sign*1,duck:1};
}
function branch(mount,sign){
  const cfg={...defaults,mount,noise:false,pitch:8,split:sign*9};
  const objects=[{x:sign*7,y:164,s:188,w:21,h:13,d:7,rho:.81},
    {x:sign*-25,y:146,s:251,w:19,h:27,d:5,rho:.19}];
  const read=createArray(cfg,objects,makeRig),receive=division(cfg),arrivals=new Map();
  return i=>{
    const t=i/15,p=walk(t+cfg.delay/1000,sign);
    const frame=read(walk(t,sign),i);
    const out=receive(p,frame);
    arrivals.set(frame.t,frame.points);
    if(out.source){
      assert.ok(arrivals.get(out.captured).includes(out.source));
      assert.ok(out.captured<=p.t-cfg.delay/1000+1e-8);
    }
    return {views:frame.views,out};
  };
}

test('audit: mirror signed split, eyes, pixel columns, measured support and pressure together',()=>{
  for(const mount of ['pair','dual']){
    const a=branch(mount,1),b=branch(mount,-1);
    let early=0;
    for(let i=0;i<22;i++){
      const x=a(i),y=b(i);
      for(let k=0;k<2;k++){
        const left=x.views[k],right=y.views[1-k];
        for(let j=0;j<64;j++){
          const mirror=j^7;
          assert.ok(Math.abs(left.depth[j]-right.depth[mirror])<1e-3);
        }
      }
      const u=x.out,v=y.out;
      assert.ok(Math.abs(u.left-v.right)<1e-4&&Math.abs(u.right-v.left)<1e-4);
      assert.equal(u.captured,v.captured);
      if(!u.source)continue;
      assert.ok(Math.abs(u.source[0]+v.source[0])<1e-3);
      for(const axis of [1,2])assert.ok(Math.abs(u.source[axis]-v.source[axis])<1e-3);
      const atVerification=u.source[2]-u.captured*defaults.speed-defaults.speed*defaults.delay/1000;
      if(atVerification>13+defaults.speed*.65)early++;
    }
    assert.ok(early>0,mount+' never verified before fallback');
  }
});

test('audit: v2 delayed packets alone suffice; no future frame, histogram or revised past output',()=>{
  // Non-integral delay in 60 Hz ticks; three sub-exposures span multiple poses.
  const cfg={...defaults,delay:119,exposure:27,pitch:8,seed:1703};
  const sample=createPipeline(cfg,scene,false),baseline=createFeedback(cfg,false);
  const confirm=temporal(cfg,'confirm'),refine=temporal(cfg,'refine');
  const delivered=new Map(),live=[];
  let changed=0,active=0;
  for(let tick=0;tick<95;tick++){
    const p=walk(tick/60);
    const {frame,feedback}=sample(p);
    if(tick<8||tick%4!==0)assert.equal(frame,null);
    else{
      assert.equal(frame.t,(tick-8)/60);
      for(const view of frame.views)
        Object.defineProperty(view,'zones',{get(){throw Error('read raw histogram')}});
      for(const point of frame.points)Object.freeze(point);
      delivered.set(frame.t,frame.points);
    }
    assert.deepEqual(baseline(p,frame),feedback);
    const packet=frame??{t:p.t+.01,get views(){throw Error('read future frame')}};
    const raw=confirm(p,packet),fine=refine(p,packet);
    if(!frame)assert.equal(raw.update.length,0);
    assert.deepEqual(fine.update.map(pt=>pt[2]),raw.update.map(pt=>pt[2]));
    for(const [i,pt] of raw.update.entries()){
      assert.ok(frame.points.some(q=>q.every((v,j)=>v===pt[j])));
      if(pt.some((v,j)=>v!==fine.update[i][j]))changed++;
    }
    for(const v of [raw,fine]){
      if(v.source){
        active++;
        assert.ok(v.captured+cfg.delay/1000<=p.t+1e-8);
        assert.ok(delivered.get(v.captured).some(q=>q[2]===v.source[2]));
      }
      // Retain published values by reference while later measurements refine
      // internal history. No online correction may rewrite an earlier alert.
      live.push([v,structuredClone(v)]);
    }
  }
  assert.ok(changed>0&&active>0);
  for(const [published,original] of live)assert.deepEqual(published,original);
});
