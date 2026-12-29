import test from 'node:test';
import assert from 'node:assert/strict';
import {inertialTrack,sampleIMU,estimator} from './imu.mjs';
import {shift} from './shift.mjs';

const stream=(kind,seed,offset)=>sampleIMU(inertialTrack(kind,seed,offset).ideal,seed);

test('angles match the original estimator bit for bit, including sparse and repeated calls',()=>{
  const args=['rough',73,-2];
  const base=estimator(stream(...args)),dense=shift(stream(...args)),sparse=shift(stream(...args));
  for(let i=0;i<=600;i++){
    const t=i/60;
    const {pitch,roll,yaw,...d}=dense(t);
    assert.deepEqual({pitch,roll,yaw},base(t));
    if(i%23===0){
      const expected={pitch,roll,yaw,...d};
      assert.deepEqual(sparse(t),expected);
      assert.deepEqual(sparse(t),expected);
    }
  }
});

test('one six-axis stream, exactly one read per delivered sample, never future data',()=>{
  const requests=[],sensor=stream('walk',39,2);
  const read=shift(k=>{requests.push(k);return sensor(k)});
  for(const t of [0,.0079,.008,.016,.018,.537,1,2.573,5,5]){
    read(t);
    const expected=[];
    for(let i=-100;i/100+.008<=t;i++)expected.push(i);
    assert.deepEqual(requests,expected);
  }
  assert.throws(()=>read(4.99),RangeError);
  assert.throws(()=>read(Infinity),RangeError);
});

test('stationary IMU does not turn bias or random walk into position drift',()=>{
  const read=shift(stream('static',597,-2));
  for(let i=0;i<=300;i++){
    const {dx,dy,ds}=read(i/5);
    assert.deepEqual([dx,dy,ds],[0,0,0]);
  }
});

test('documented failure: pure translation without rotational evidence is rejected',()=>{
  const w=2*Math.PI;
  // x(t) = 1 - cos(w*t) cm after t=0, all angles zero.
  const read=shift(k=>[k<0?0:w*w*Math.cos(w*k/100)/980.665,1,0,0,0,0]);
  assert.equal(read(3.5).dx,0); // actual displacement 2 cm
});

// Paired inertial fixtures only; disjoint from algorithm development seeds.
for(const kind of ['walk','rough']){
  test(kind+' paired displacement RMSE, startup and >1 s',t=>{
    const buckets={startup:[],later:[],steady:[]};
    for(const seed of [314,907,2011,3671,8315,11123,15383,18261]){
      for(const offset of [-2,2]){
        const track=inertialTrack(kind,seed,offset),read=shift(sampleIMU(track.ideal,seed));
        for(let i=1;i<=120;i++){
          const time=i/15,actual=track.at(time),out=read(time);
          const a=['dx','dy','ds'].map(k=>actual[k]);
          const e=['dx','dy','ds'].map(k=>out[k]-actual[k]);
          const errors=[...a,...e].map(x=>x*x);
          buckets[i<=15?'startup':'later'].push(errors);
          if(i>30)buckets.steady.push(errors);
        }
      }
    }
    for(const [name,rows] of Object.entries(buckets)){
      const rms=rows[0].map((_,j)=>Math.sqrt(rows.reduce((sum,r)=>sum+r[j],0)/rows.length));
      const raw=rms.slice(0,3),est=rms.slice(3);
      t.diagnostic(name+' n='+rows.length+' [x,y,s,vector] cm: '+
        [raw,est].map(a=>[...a,Math.hypot(...a)].map(x=>x.toFixed(4)).join(' / ')).join(' -> '));
      assert.ok(Math.hypot(...est)<Math.hypot(...raw));
      if(name==='later')for(let j=0;j<3;j++)assert.ok(est[j]<raw[j]);
    }
  });
}
