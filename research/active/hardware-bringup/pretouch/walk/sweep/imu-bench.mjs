// Small independent motion fixtures only. No ToF, contact labels or study data.
import {motion} from './imu.mjs';

const axes=['pitch','roll','yaw'];
const seeds=[7139,4781,1139,923],offsets=[-2,2];
const hz=15,seconds=8,nominal={pitch:6,roll:0,yaw:0};

export function errors(kind){
  const sums={nominal:[0,0,0],startup:[0,0,0],live:[0,0,0]};
  let count=0;
  for(const seed of seeds)for(const offset of offsets){
    const m=motion(kind,seed,offset),startup=m.read(0);
    for(let i=1;i<=seconds*hz;i++){
      const t=i/hz,truePose=m.at(t),live=m.read(t);
      for(const [name,estimate] of Object.entries({nominal,startup,live})){
        for(const [j,key] of axes.entries())sums[name][j]+=(estimate[key]-truePose[key])**2;
      }
      count++;
    }
  }
  const rmse=Object.fromEntries(Object.entries(sums).map(([name,s])=>
    [name,s.map(n=>Math.sqrt(n/count))]));
  return {count,rmse};
}

if(import.meta.main){
  const results={walk:errors('walk'),rough:errors('rough')};
  console.log(JSON.stringify({axes,seeds,offsets,hz,seconds,results},null,2));
}
