import {test} from 'node:test';
import assert from 'node:assert/strict';
import {BASE,MODELS,SCENES,config,block,railZ,body,headAt,RATE,LENS_Z,lensY} from './model.mjs';
import {sweep,contacts} from './contact.mjs';
import {makeCamera} from './observe.mjs';
import {run,latest,suite,aggregate} from './lab.mjs';
import {policy} from './predict.mjs';
import {forkExample} from './fork.mjs';
const near=(a,b,tol=1e-8)=>assert.ok(Math.abs(a-b)<=tol,a+' differs from '+b);

test('continuous contact: thin plane, grazing, corner, stationary and embedded',()=>{
  const unit=[1,1,1],s={lo:[0,-1,-.001],hi:[10,1,0]};
  near(sweep([-1,0,10],[-1,0,-40],unit,s).fraction,.2);
  assert.equal(sweep([-1.001,0,10],[-1.001,0,-40],unit,s),null);
  near(sweep([-.6,0,10],[-.6,0,-40],unit,s).fraction,9.2/50);
  near(sweep([1,0,0],[1,0,0],unit,s).fraction,0);
  assert.equal(sweep([1,0,4],[1,0,4],unit,s),null);
  near(sweep([-2,0,0],[2,0,0],unit,s).fraction,.25);
});

test('head 20 cm: both frames identical except for pose; reference contact at 2.51 s',()=>{
  const a=run({shift:0}),b=run({shift:8});
  assert.equal(a.hit,null);
  near(b.hit.time,(310-11*.8)/120);
  assert.deepEqual(b.hit.point,[14,162.5,0]);
  for(let i=0;i<a.frames.length;i++){
    const x=a.frames[i],y=b.frames[i];
    assert.deepEqual(x.points,y.points);
    for(const k of ['A','B'])assert.deepEqual(x.predictions[k],y.predictions[k]);
  }
  assert.equal(a.results.A.outcome,'false');assert.equal(b.results.B.outcome,'miss');
  assert.equal(a.results.C.outcome,'quiet');assert.equal(b.results.C.outcome,'timely');
});

test('independent dense sample oracle for difficult tilted, deep and sideways incursions',()=>{
  for(const motion of ['fixed','late','return'])for(const edge of [-4,5,9,14,19,29])
  for(const level of [130,145,153,163,174,182]){
    const c=config({motion,shift:motion==='return'?-10:9,edge,level,thick:5,depth:90,speed:158});
    const {lo,hi}=block(c);
    // Uniform 0.08 cm rail increments, including time of entry into the Z range.
    let first=null;
    for(let z=14;z>=-105;z-=.08){
      const t=(310-z)/c.speed;
      if(body(c.height,headAt(c,t)).some(({p,r})=>{
        const center=[p[0],p[1],p[2]+z];
        return center.reduce((sum,v,i)=>sum+(Math.max(lo[i]-v,0,v-hi[i])/r[i])**2,0)<=1+1e-10;
      })){first=t;break}
    }
    const calculated=contacts(c)[0];
    if(first===null)assert.equal(calculated,undefined);
    else near(calculated.time,first,.081/c.speed);
  }
});

test('rendered pixels lie on visible surfaces, no geometry metadata in model observations',()=>{
  for(const pitch of [-14,0,18]){
    const c=config({pitch,depth:75}),cam=makeCamera(c),box=block(c);
    let count=0;
    for(let i=0;i<40;i++){
      const f=cam(i,i/RATE);
      assert.deepEqual(Object.keys(f).sort(),['cols','points','pose','rows','time']);
      for(const p of f.points){
        const pos=[p.x,p.y,railZ(c,f.time)-p.d];
        assert.ok(pos.every((v,j)=>v>=box.lo[j]-1e-6&&v<=box.hi[j]+1e-6));
        assert.ok(pos.some((v,j)=>Math.min(Math.abs(v-box.lo[j]),Math.abs(v-box.hi[j]))<1e-6));
        count++;
      }
    }
    assert.ok(count>0);
  }
  const f=makeCamera(BASE)(0,0),p=f.points[0];
  near(p.d,310);
  near(p.y,lensY(BASE.height)+(310+LENS_Z)*(1-2*(Math.floor(p.pixel/f.cols)+.5)/f.rows)*Math.tan(29*Math.PI/180));
});

test('C needs measured offset, not an oracle; blind range and delay are preserved',()=>{
  assert.throws(()=>policy('C',BASE)({time:0,points:[]},0));
  const t=run({delay:400});
  assert.equal(latest(t,.39),null);near(latest(t,.4).time,0);
  const empty=run({sensor:'sparse',pitch:-20,level:170,thick:1,edge:-40});
  assert.ok(empty.hit);
  assert.equal(empty.validFrames,0);assert.equal(empty.results.C.outcome,'miss');
  const bare=run(SCENES[7][1]);
  assert.equal(bare.results.C.lost,true);
  assert.equal(run({...bare.config,hold:800}).results.C.lost,false);
  assert.equal(run(SCENES[6][1]).results.C.outcome,'miss');
});

test('late motion changes neither contact nor any A/B output, including under noise',()=>{
  for(const sensor of ['fine','rough','sparse']){
    const a=run({sensor}),b=run({sensor,motion:'late'});
    near(a.hit.time,b.hit.time);
    assert.deepEqual(a.frames.map(f=>f.points),b.frames.map(f=>f.points));
    for(const k of ['A','B']){
      assert.deepEqual(a.frames.map(f=>f.predictions[k]),b.frames.map(f=>f.predictions[k]));
      const {lead:leadA,...restA}=a.results[k],{lead:leadB,...restB}=b.results[k];
      assert.deepEqual(restA,restB);
      if(leadA===null)assert.equal(leadB,null);else near(leadA,leadB);
    }
    if(sensor==='fine')assert.equal(b.results.C.outcome,'late');
  }
});

test('fork: identical delivered history through deadline, different futures',()=>{
  const {straight,drift,at,move,count}=forkExample();
  assert.equal(straight.hit,null);
  assert.equal(drift.hit.part,'head');
  near(drift.hit.time-at,.8);near(move-at,.22);assert.equal(count,19);
  assert.deepEqual(straight.frames.slice(0,count),drift.frames.slice(0,count));
  assert.ok(straight.frames.every((f,i)=>f.pose===drift.frames[i].pose||f.time>move));
  assert.equal(straight.results.A.outcome,'false');
  assert.equal(drift.results.C.outcome,'late');
});

test('replay is deterministic and configuration is bounded',()=>{
  const c={sensor:'rough',seed:377};
  assert.deepEqual(run(c),run(c));
  assert.notDeepEqual(run(c).frames[0],run({...c,seed:378}).frames[0]);
  for(const bad of [{speed:0},{sensor:'missing'},{delay:-1},{bogus:1},{edge:NaN},{shift:4.9}])assert.throws(()=>run(bad));
  const configs=Array.from(suite());
  assert.equal(new Set(configs.map(c=>JSON.stringify(c))).size,960);
  const sample=configs.slice(0,6).map(c=>run(c,false));
  const {all}=aggregate(sample);
  for(const k of MODELS)assert.equal(all[k].timely+all[k].late+all[k].miss+all[k].false+all[k].quiet,all.total);
});
