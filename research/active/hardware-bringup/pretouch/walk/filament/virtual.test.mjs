import test from 'node:test';
import assert from 'node:assert/strict';
import {body} from '../../model.mjs';
import {sweep} from '../../contact.mjs';
import {inertialTrack} from '../sweep/imu.mjs';
import {pixelBuses,raster} from './pixels-camera.mjs';
import {extractSpots} from './pixels.mjs';
import {replayMarkers} from './marker.mjs';
import {variants} from './bridge.mjs';
import {project,render,faults} from './virtual-rig.mjs';
import {oneSpot,replay} from './one-spot.mjs';
import {windows} from './range-budget.mjs';
import {costs,region} from './transport.mjs';

const still={lean:0,roll:0,yaw:0,pitch:0};
const lens=inertialTrack('static',0,4).at(0);
const view=(lean,options)=>project({...still,lean},lens,options).map(p=>p.uv);
const packet=(t,spots)=>({t,arrival:t,orientation:{pitch:10,yaw:0,roll:0},spots});
const poses=Array.from({length:105},(_,i)=>({...still,t:i/60,x:0,duck:0,
  lean:6*Math.sin(i/22),yaw:20*Math.sin(i/12),roll:9*Math.sin(i/6)}));

test('opposite head offsets can have identical visible dots but different contacts',()=>{
  const a=view(-2,{markX:2}),b=view(2,{markX:-2});
  assert.equal(a.length,2);
  assert.deepEqual(a,b);
  assert.deepEqual(a,view(0));
  const picture=p=>raster(p,147,'room').buffer;
  assert.deepEqual(picture(a),picture(b));
  assert.equal(extractSpots(picture(a)).length,2);
  const box={lo:[10,155.5,200],hi:[50,157.5,202]};
  const contacts=lean=>body(170,lean)
    .filter(({p,r})=>sweep(p,[p[0],p[1],400],r,box)).map(x=>x.id);
  assert.deepEqual(contacts(-2),[]);
  assert.deepEqual(contacts(2),['head']);
});

test('rerender matches original grey observations, shutter, drop and delivery clocks',()=>{
  const unit={kind:'rough',wearSeed:4,offset:4},seed=109;
  const buses=render(poses,seed,unit);
  assert.equal(faults.length,16);
  for(const light of ['room','mixed','backlit']){
    const [base]=pixelBuses(poses,seed,{name:'normal',unit,light},[extractSpots]);
    assert.deepEqual(buses[light],base);
    assert.deepEqual(replay(base,poses.length).out.map(v=>v.fade),
      variants(replayMarkers(base,poses.length)).fade);
  }
  const {zero,packets}=buses.room;
  for(const bus of Object.values(buses)){
    assert.deepEqual(bus.packets.map(({spots,...p})=>p),packets.map(({spots,...p})=>p));
  }
  for(const side of ['left','right']){
    assert.deepEqual(buses['start-'+side].packets,packets);
    assert.notDeepEqual(buses['start-'+side].zero,zero);
    assert.deepEqual(buses['slip-'+side].zero,zero);
    for(const [i,p] of packets.entries()){
      if(p.t<=.4)assert.deepEqual(buses['rail-'+side].packets[i],p);
      if(p.t<.6||p.t>=1.4)assert.deepEqual(buses['mask-'+side].packets[i],p);
      if(p.t>.6)assert.deepEqual(buses['slip-'+side].packets[i],buses['fixed-'+side].packets[i]);
    }
  }
});

test('one dot needs a previous pair, a unique match and a hard expiration',()=>{
  const single=t=>packet(t,[view(4)[0]]);
  const {tick}=oneSpot([]);
  assert.equal(tick(0,single(0)).used,false);
  const pair=packet(.05,view(2).reverse());
  tick(.05,pair);
  assert.equal(tick(.20,single(.20)).used,false);
  const x=tick(.30,single(.30));
  assert.ok(x.used&&Math.abs(x.cm-4)<1e-8);
  assert.equal(tick(.31,packet(.31,[[160,120]])).used,false);
  assert.equal(tick(.32,single(.32)).used,true);
  assert.equal(tick(.48).used,false);
  assert.equal(tick(.60,single(.60)).used,true);
  assert.equal(tick(.67,single(.67)).used,false);
  assert.equal(tick(.70).cm,0);
  assert.throws(()=>tick(.71,single(.72)),/Early/);
});

test('a future packet cannot influence earlier estimates',()=>{
  const first=packet(0,view(4)),p={...packet(.25,[view(6)[0]]),arrival:.35};
  const before=replay({zero:[],packets:[first]},21);
  const after=replay({zero:[],packets:[first,p]},22);
  assert.deepEqual(after.out.slice(0,21),before.out);
  assert.equal(after.out[21].used,true);
});

test('the three alternate windows obey the byte limit and exact crop boundaries',()=>{
  const full=Float32Array.from({length:24*46},(_,i)=>i);
  assert.deepEqual(Object.values(windows).map(v=>costs(v).bytes),[3000,3000,2848,2848]);
  for(const layout of Object.values(windows)){
    const {x,y,width,height,lo,bins}=layout;
    const wanted=full.filter(i=>{
      const z=8+Math.floor(i/46),col=z%8,row=z>>3,bin=i%46+15;
      return x<=col&&col<x+width&&y<=row&&row<y+height&&lo<=bin&&bin<lo+bins;
    });
    assert.equal(wanted.length,width*height*bins);
    assert.deepEqual(region(layout)(full),wanted);
  }
});
