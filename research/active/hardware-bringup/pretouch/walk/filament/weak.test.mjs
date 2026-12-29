import {test} from 'node:test';
import assert from 'node:assert/strict';
import {createOptical} from '../sweep/optical.mjs';
import {profiles} from '../sweep/acquisition.mjs';
import {createWeak,mergeWeak,weakReader,weakWindow} from './weak.mjs';

const blank=()=>new Float32Array(64);
function pulse(zones,i=36,scale=1){
  const counts=new Float32Array(64*120).fill(10);
  for(const z of zones){
    for(const [k,v] of [1,3,6,8,6,3,1].entries())counts[z*120+i+k-3]+=v*scale;
  }
  return counts;
}

test('post-detection observer reproduces pure noise and preserves every standard field',()=>{
  const cam={t:0,x:0,y:0,s:0,pitch:6};
  const scene=[{x:4,y:27,s:124,w:72,h:2,d:3,rho:.07}];
  const slots=[cam,cam,{...cam,s:2},{...cam,s:3}];
  for(const objects of [[],scene]){
    for(const dual of [false,true]){
      const cfg={...profiles.field,dual,noise:true,seed:177,ambient:51,quality:true};
      const normal=createOptical(cfg,objects)(cam,0,slots);
      const check=createOptical({...cfg,keepZones:true},objects)(cam,0,slots);
      let observed;
      const sensor=createOptical(cfg,objects,(counts,bg)=>{observed={counts:counts.slice(),bg}});
      assert.deepEqual(sensor(cam,0,slots),normal);
      const {weak,...ordinary}=createWeak(cfg,objects)(cam,0,slots);
      assert.deepEqual(ordinary,normal);
      for(const [z,q] of check.zones.entries()){
        assert.equal(q.ambient,observed.bg);
        assert.deepEqual(q.hist,observed.counts.slice(z*120,(z+1)*120));
      }
      assert.deepEqual(weak,weakReader(cfg)(0,ordinary.depth,observed.counts,observed.bg));
    }
  }
  assert.throws(()=>createOptical({},[],42));
});

test('a stripe needs local support and never joins across a row, gap or front surface',()=>{
  for(const zs of [[19],[15,16],[18,20]]){
    const weak=weakReader()(0,blank(),pulse(zs,36,1.5),10);
    assert.equal(weak.low.length,3*zs.length);
    assert.deepEqual(weak.track,[]);
  }
  const d=blank(),h=pulse([19,20],36,1.5);
  const a=weakReader()(0,d,h,10);
  assert.equal(a.line.length,6);
  assert.deepEqual(a.line,a.track);
  assert.deepEqual(a.window,a.track);
  d[19]=70;d[20]=290;
  const weak=weakReader()(0,d,h,10);
  assert.equal(weak.low.length,0);
  assert.deepEqual(weak.line,[20,a.line[4],a.line[5]]);
  const raw={depth:d,weak,signal:new Float32Array(64).fill(12)};
  const replacement=mergeWeak(raw,'line');
  assert.equal(replacement.depth[19],70);
  assert.equal(replacement.depth[20],a.line[4]);
  assert.equal(replacement.signal[20],42);
  assert.equal(d[20],290);
  assert.equal(raw.signal[20],12);
  assert.throws(()=>mergeWeak(raw,'missing'));
});

test('the previous stripe can rescue two weak cells only on a compatible new capture',()=>{
  const now=pulse([19,20]),prior=pulse([11,12],38);
  for(const dt of [0,1/15,.4]){
    const read=weakReader();
    assert.deepEqual(read(0,blank(),prior,10).track,[]);
    const weak=read(dt,blank(),now,10);
    assert.deepEqual(weak.low,[]);
    assert.deepEqual(weak.line,[]);
    assert.equal(weak.track.length,dt===1/15?6:0);
    assert.deepEqual(weak.track,weak.window);
  }
  const feed=weakReader();
  feed(0,blank(),pulse([19,20],47),10);
  assert.deepEqual(feed(1/15,blank(),now,10).track,[]);
});

test('restricted path is invariant to arbitrary counts outside its 24 by 46 window',()=>{
  const {lo,hi,first,end}=weakWindow;
  assert.equal((hi-lo)*(end-first),24*46);
  for(const i of [lo+3,lo+4,36,hi-5,hi-4]){
    const x=pulse([19,20],i,1.5);
    const y=x.map((v,k)=>{
      const z=Math.floor(k/120),j=k%120;
      return z>=first&&z<end&&j>=lo&&j<hi?v:(k*93+19)%451;
    });
    const a=weakReader()(0,blank(),x,10);
    const b=weakReader()(0,blank(),y,10);
    assert.deepEqual(a.window,b.window);
    assert.equal(a.window.length,i<lo+4||i>=hi-4?0:6);
  }
  const extra=pulse([3,4],38),sparse=weakReader();
  sparse(0,blank(),extra,10);
  const next=sparse(1/15,blank(),pulse([11,12],36),10);
  assert.equal(next.track.length,6);
  assert.equal(next.window.length,0);
  assert.throws(()=>weakReader()(0,blank(),[1],10));
});
