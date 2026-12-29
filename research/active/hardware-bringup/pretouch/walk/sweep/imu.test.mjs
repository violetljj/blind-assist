import test from 'node:test';
import assert from 'node:assert/strict';
import {estimator,inertialTrack,motion} from './imu.mjs';
import {errors} from './imu-bench.mjs';

const rad=Math.PI/180;
function near(a,b,epsilon=1e-7){
  assert.ok(Math.abs(a-b)<epsilon,`${a} vs ${b}`);
}
function rotate({pitch,roll,yaw},[x,y,s]){
  const p=pitch*rad,r=roll*rad,w=yaw*rad;
  const rx=x*Math.cos(r)-y*Math.sin(r),ry=x*Math.sin(r)+y*Math.cos(r);
  const py=ry*Math.cos(p)+s*Math.sin(p),ps=s*Math.cos(p)-ry*Math.sin(p);
  return [rx*Math.cos(w)+ps*Math.sin(w),py,ps*Math.cos(w)-rx*Math.sin(w)];
}
const dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2];

test('ideal force and local gyro agree with numerical derivatives of the optical trajectory',()=>{
  const track=inertialTrack('rough',4792,-2),h=1e-5;
  for(const t of [-.2,.13,.58,1.93,6.12]){
    const before=track.at(t-h),now=track.at(t),after=track.at(t+h),z=track.ideal(t);
    const force=['dx','dy','ds'].map(k=>(before[k]-2*now[k]+after[k])/(h*h*980.665));
    force[1]+=1;
    const basis=[[1,0,0],[0,1,0],[0,0,1]];
    const cols=basis.map(b=>rotate(now,b));
    const d=basis.map(b=>{
      const a=rotate(before,b);
      return rotate(after,b).map((x,i)=>(x-a[i])/(2*h));
    });
    for(let i=0;i<3;i++){
      near(z[i],dot(cols[i],force),2e-6);
      near(z[i+3],dot(cols[(i+2)%3],d[(i+1)%3]));
    }
  }
});

test('static means no lens movement, not a noiseless IMU; walking starts from rest',()=>{
  const m=motion('static',3);
  const rest={pitch:6,roll:0,yaw:0,dx:0,dy:0,ds:0};
  for(const t of [-1,0,1,4])assert.deepEqual(m.at(t),rest);
  assert.equal(m.read(0).yaw,0);
  assert.notEqual(m.read(0).pitch,6);
  const walk=motion('walk',3,2),rough=motion('rough',3,2);
  const q=walk.at(0);
  assert.equal(q.pitch,8);
  assert.ok(Math.abs(q.roll)<=2&&Math.abs(q.yaw)<=2&&q.yaw!==0);
  assert.equal(walk.read(0).yaw,0);
  assert.deepEqual(walk.at(-2),q);
  assert.deepEqual(rough.at(0),q);
  for(const k of Object.keys(q))near(rough.at(2)[k]-q[k],2*(walk.at(2)[k]-q[k]));
});

test('warmup estimates gravity tilt and gyro offset; yaw is relative, no undelivered data',()=>{
  const p=8*rad,r=-1.4*rad,requests=[];
  const read=estimator(k=>{
    requests.push(k);
    const rate=Math.max(0,k/100);
    const x=Math.cos(p)*Math.sin(r),y=Math.cos(p)*Math.cos(r),s=Math.sin(p);
    return [x,y,s,.13+rate*x,.07+rate*y,-.11+rate*s];
  });
  const a=read(0);
  assert.deepEqual(requests,Array.from({length:100},(_,i)=>i-100));
  near(a.pitch,8);near(a.roll,-1.4);near(a.yaw,0);
  read(.0079);assert.equal(requests.at(-1),-1);
  read(.008);assert.equal(requests.at(-1),0);
  const b=read(.537);
  assert.equal(requests.at(-1),52);
  near(b.pitch,8);near(b.roll,-1.4);
  near(b.yaw,(.52*.52/2+.017*.52)/rad);
  assert.deepEqual(read(.537),b);
  assert.throws(()=>read(.2),RangeError);
});

test('high specific force is not a gravity fix',()=>{
  const read=estimator(k=>k<0?[0,1,0,0,0,0]:[1,1,0,0,0,0]);
  near(read(1).roll,0);
});

test('sampling truth in any order and sparse IMU queries cannot change the stream',()=>{
  const a=motion('rough',923,2),b=motion('rough',923,2);
  for(let i=0;i<=120;i++){
    a.at(10-i/10);
    const r=a.read(i/15);
    if(i%5===0){
      assert.deepEqual(r,b.read(i/15));
      assert.deepEqual(a.at(i/15),b.at(i/15));
    }
  }
  assert.throws(()=>motion('bad',1),RangeError);
  assert.throws(()=>motion('static',3).read(-.1),RangeError);
});

test('paired short fixtures show tilt improvement but residual yaw error',()=>{
  for(const kind of ['walk','rough']){
    const {count,rmse:{startup,nominal,live}}=errors(kind);
    assert.equal(count,960);
    assert.ok(startup[0]<nominal[0]);
    assert.equal(startup[2],nominal[2]);
    assert.ok(live[0]<startup[0]&&live[1]<startup[1]);
    assert.ok(live[2]>.5&&live[2]<startup[2]);
  }
});
