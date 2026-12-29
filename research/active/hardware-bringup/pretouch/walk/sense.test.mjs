import {test} from 'node:test';
import assert from 'node:assert/strict';
import {createFeedback,createSensor,rig} from './sense.mjs';

const cfg={height:176,speed:120,mount:'chest',res:24,pitch:0,fov:82,delay:100,hold:800,noise:false,seed:17};
const pose={x:0,t:0,s:0,duck:0,lean:0};
const wall={x:0,y:135,s:121,w:1000,h:1000,d:10};
const near=(a,b,tol=1e-6)=>assert.ok(Math.abs(a-b)<tol,`${a} differs from ${b}`);
const frame=(t,...points)=>({t,points});

test('mounts track upper-body displacement but only head follows lean',()=>{
  const p={...pose,x:3,s:5,lean:-8,duck:12};
  const positions=mount=>rig({...cfg,mount},p).map(r=>[r.x,r.y,r.s]);
  assert.deepEqual(positions('head'),[[-5,150.5,17]]);
  assert.deepEqual(positions('dual'),[[-14,125,18],[20,125,18]]);
  assert.deepEqual(positions('chest'),[[3,123,21]]);
  for(const [res,rows] of [[8,8],[24,16],[48,32]]){
    const [r]=rig({...cfg,res},p);
    assert.equal(r.rows,rows);assert.equal(r.cols,res);
    near(Math.tan(r.vfov*Math.PI/360)/Math.tan(r.fov*Math.PI/360),rows/res);
  }
});

test('nearest hit, including a near-blind occluder, blocks farther depth in either object order',()=>{
  // At pitch 0 the camera is at s=16. A face at s=36 invalidates
  // the corresponding pixels even though a farther wall would be measurable.
  const half={...wall,s:41,x:250,w:500};
  const f=createSensor(cfg,[wall,half])(pose,0);
  assert.deepEqual(f,createSensor(cfg,[half,wall])(pose,0));
  assert.equal(f.points.length,192);
  assert.ok(f.views[0].depth instanceof Float32Array);
  assert.ok(f.views[0].depth.every((d,i)=>i%24<12?d===100:d===0));
  const nearWall={...half,s:61};
  const g=createSensor(cfg,[wall,nearWall])(pose,0);
  assert.ok(g.views[0].depth.every((d,i)=>i%24<12?d===100:d===40));
  for(const depth of [-10,0,24,25,400,401]){
    const h=createSensor(cfg,[{...wall,s:21+depth}])(pose,0);
    assert.ok(h.views[0].depth.every(x=>x===(depth>=25 && depth<=400?depth:0)));
  }
  assert.equal(createSensor(cfg,[])(pose,0).points.length,0);
});

test('tilted dual-camera returns reproject to the same pixel and lie on box faces',()=>{
  const p={...pose,t:1,x:4,duck:7,s:32};
  const objects=[
    {x:19,y:155,s:140,w:50,h:25,d:14},
    {x:-35,y:147,s:182,w:84,h:40,d:35},
    {x:0,y:132,s:241,w:170,h:12,d:16}
  ];
  for(const pitch of [-12,0,19]){
    const f=createSensor({...cfg,mount:'dual',res:48,pitch},objects)(p,15);
    const sn=Math.sin(pitch*Math.PI/180),cs=Math.cos(pitch*Math.PI/180);
    let n=0;
    for(const eye of f.views){
      const focal=eye.cols/(2*Math.tan(eye.fov*Math.PI/360));
      eye.depth.forEach((d,k)=>{
        if(!d)return;
        const [x,y,s]=f.points[n++];
        near((y-eye.y)*sn+(s-eye.s)*cs,d);
        near(eye.cols/2+(x-eye.x)*focal/d,k%eye.cols+.5);
        near(eye.rows/2-((y-eye.y)*cs-(s-eye.s)*sn)*focal/d,Math.floor(k/eye.cols)+.5);
        assert.ok(objects.some(b=>{
          const dist=Math.max(Math.abs(x-b.x)-b.w/2,Math.abs(y-b.y)-b.h/2,Math.abs(s-b.s)-b.d/2);
          return Math.abs(dist)<.0001;
        }));
      });
    }
    assert.ok(n>10);assert.equal(n,f.points.length);
  }
});

test('noise is bounded and replayable by exposure, and dropout does not reveal the rear wall',()=>{
  const noisy={...cfg,noise:true,res:48};
  const sample=createSensor(noisy,[wall,{...wall,s:310}]);
  const f=sample(pose,23),d=f.views[0].depth;
  assert.deepEqual(f,sample(pose,23));
  assert.notDeepEqual(d,sample(pose,24).views[0].depth);
  assert.notDeepEqual(d,createSensor({...noisy,seed:42},[wall])(pose,23).views[0].depth);
  assert.ok(d.every(x=>!x || (x>=98 && x<=102)));
  assert.ok(f.points.length>d.length/2 && f.points.length<d.length);
  assert.deepEqual(f,createSensor(noisy,[wall])(pose,23));
  assert.deepEqual(Object.keys(f).sort(),['points','t','views']);
});

test('feedback recomputes clearance from current pose, not the capture pose or object ID',()=>{
  const feed=createFeedback(cfg);
  const a=feed({...pose,t:.10},frame(0,[12,162.5,82]));
  assert.equal(a.left,0);assert.equal(a.part,'head');assert.ok(a.right>0);
  const leaned=feed({...pose,t:.12,lean:5},null);
  assert.ok(leaned.right>a.right);
  const nearer=feed({...pose,t:.2,lean:5,s:50},null);
  assert.ok(nearer.right>leaned.right);
  const clear=feed({...pose,t:.25,lean:-7,s:50},null);
  assert.equal(clear.part,null);assert.equal(clear.right,0);assert.equal(clear.left,0);
  const down=feed({...pose,t:.3,duck:30,s:60},null);
  assert.equal(down.part,null);
  const after=feed({...pose,t:.35,s:110},null);assert.equal(after.part,null);
  const mirrored=createFeedback(cfg)({...pose,t:.10},frame(0,[-12,162.5,82]));
  near(a.right,mirrored.left);assert.equal(mirrored.right,0);
  const left=createFeedback(cfg)({...pose,t:.10},frame(0,[-18,137,38]));
  assert.equal(left.part,'left');assert.equal(left.right,0);assert.ok(left.left>.8);
});

test('empty, missing and future frames cannot lock an alert; visualization thinning is not scoring',()=>{
  const feed=createFeedback(cfg);
  assert.equal(feed(pose,null).confidence,0);
  assert.equal(feed(pose,frame(.4,[0,162,20])).part,null);
  const cloud=Array.from({length:4000},()=>[67,162,100]);cloud[0]=[0,162,35];
  const first=feed({...pose,t:.1},frame(0,...cloud));
  assert.ok(first.points.length<=384);assert.equal(first.part,'head');
  assert.equal(first.right,first.left);assert.ok(first.right>.8);
  const held=feed({...pose,t:.25},frame(.15));
  assert.ok(held.confidence<first.confidence && held.confidence>0);
  assert.equal(held.part,'head');
  const expired=feed({...pose,t:1.1},null);
  assert.deepEqual(expired,{part:null,left:0,right:0,confidence:0,points:[],source:null,captured:null});
  assert.deepEqual(first.source,[0,162,35]);assert.equal(first.captured,0);
  const noHold=createFeedback({...cfg,hold:0});
  noHold({...pose,t:.10},frame(0,[0,162,45]));
  assert.equal(noHold({...pose,t:.15},null).part,'head');
  assert.equal(noHold({...pose,t:.17},frame(1/15)).part,null);
});
