import {test} from 'node:test';
import assert from 'node:assert/strict';
import {createOptical} from './optical.mjs';

const cfg={keepZones:true,quality:true,dual:true,seed:47};
const c={x:0,y:0,s:0,t:.4,pitch:0,roll:0,yaw:0};
const panel=(d,rho=.5)=>({x:0,y:0,s:d+1,w:500,h:500,d:2,rho});
const mixed=[{...panel(100),x:-70,w:130},panel(200,.86)];
const slots=Uint8Array.from({length:64},(_,i)=>(i*3+(i>>3))%4);
const grids=[4,8,12,16];

test('default is 4×4; stationary slots do not multiply budget, noise or returns',()=>{
  const sensors={...cfg,noise:true,exposure:6.25};
  const reference=createOptical(sensors,mixed)(c,2);
  assert.ok(reference.secondary.some(x=>x>0));
  for(const sub of grids){
    const single=createOptical({...sensors,sub},mixed)(c,2);
    if(sub===4)assert.deepEqual(single,reference);
    const slotted=createOptical({...sensors,sub,slots},mixed);
    for(const n of [4,12]){
      const samples=Array.from({length:n},(_,i)=>({...c,t:i/100}));
      assert.deepEqual(slotted(c,2,samples),single);
    }
  }
});

test('each zone matches exactly its own moving slot rendered independently',()=>{
  for(const per of [1,3]){
    const samples=Array.from({length:4*per},(_,i)=>{
      const k=Math.floor(i/per),j=k===2?0:i%per;
      return {...c,x:k+j*.25,y:-k,s:k*8+j*.2,pitch:k,roll:-j,yaw:k+j};
    });
    const map=Array.from(slots);
    const options={...cfg,sub:8,exposure:7.5,noise:true};
    const slotted=createOptical({...options,slots:map},mixed);
    map.fill(0); // configuration is captured at sensor construction
    const frame=slotted(c,5,samples);
    assert.equal(frame.t,c.t);
    const single=createOptical(options,mixed);
    const refs=Array.from({length:4},(_,k)=>single(c,5,samples.slice(k*per,(k+1)*per)));
    for(let z=0;z<64;z++){
      const ref=refs[slots[z]];
      for(const name of ['depth','signal','secondary','secondarySignal','zones'])
        assert.deepEqual(frame[name][z],ref[name][z]);
    }
  }
});

test('refinement redistributes energy; a narrow strip aliases even on a denser lattice',()=>{
  const raw=(sub,objects)=>createOptical({...cfg,ambient:0,sub},objects)(c,0);
  const mass=(sub,objects)=>raw(sub,objects).zones.reduce(
    (s,z)=>s+z.hist.reduce((a,b)=>a+b,0),0);
  const net=grids.map(sub=>mass(sub,[panel(180)])-mass(sub,[]));
  assert.ok(net.every(x=>x>0&&Math.abs(x/net[0]-1)<.0002));
  const strip={...panel(200),y:200*Math.tan(Math.PI/8)/64,h:1};
  const hits=grids.map(sub=>raw(sub,[strip]).depth.filter(d=>d>0).length);
  assert.deepEqual(hits,[0,8,8,0]);
});

test('reject malformed sub-grids, slot mappings and sample counts',()=>{
  for(const sub of [0,6,10,20,'8'])assert.throws(()=>createOptical({sub},[]),RangeError);
  for(const bad of [[],new Array(64),slots.slice(1),Array(64).fill(.5),Array(64).fill(4)])
    assert.throws(()=>createOptical({slots:bad},[]),RangeError);
  const sense=createOptical({slots},[]);
  for(const n of [0,1,3,8,13])assert.throws(()=>sense(c,4,Array(n).fill(c)),RangeError);
});
