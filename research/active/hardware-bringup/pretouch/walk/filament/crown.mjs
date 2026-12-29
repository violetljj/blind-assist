// Narrow experimental exception. Preserve every primary measured zone
// and any imminent main response. Only an interpolated patch
// within the top 28% of the head radius may wait for additional support.
export const settings=['repeat','prior','wide','confirm'];
const EPS=1e-8;
const close=(a,b)=>Math.abs(a[2]-b[2])<=8&&Math.abs(a[0]-b[0])<=20;
export function crown(height){
  if(!Number.isFinite(height))throw Error('Expected height');
  let last=-Infinity,arrived=-Infinity;
  const frames=[],seen=new Map();
  return (p,f,{kind,answers})=>{
    if(!(p.t>last))throw Error('Out of order clock');
    last=p.t;
    if(f){
      if(!(f.t<=p.t&&f.t>arrived))throw Error('Invalid exposure order');
      arrived=f.t;
      frames.push(f);
    }
    while(frames.length&&frames[0].t<p.t-.7)frames.shift();
    for(const t of seen.keys())if(t<p.t-.5)seen.delete(t);
    const base=answers.all,q=base.source,top=height-p.duck;
    const result={original:answers.allPlus};
    const use=()=>{for(const name of settings)result[name]=answers.allPlus;return result};
    if(kind!=='between'||base.part!=='head'||q[1]<top-13.5*.28)return use();
    const when=base.captured;
    if(!frames.some(v=>v.t===when))throw Error('Missing packet');
    let repeated=false;
    for(const [time,point] of seen){
      if(Math.abs(time-when)>EPS&&Math.abs(time-when)<=.24+EPS&&close(point,q)){
        repeated=true;break;
      }
    }
    seen.set(when,q);
    // Even if never confirmed, keep any alert close to contact.
    if((q[2]-p.s-11)<=.55*p.rate)return use();
    let clear=false,broad=false,lower=false;
    for(const sample of frames){
      let count=0,minY=Infinity,span=[Infinity,-Infinity];
      for(const point of sample.points){
        if(!close(point,q))continue;
        count++;
        minY=Math.min(point[1],minY);
        span[0]=Math.min(span[0],point[0]);span[1]=Math.max(span[1],point[0]);
      }
      if(count>0&&minY<top-5)lower=true;
      if(sample.t===when&&span[1]-span[0]>20)broad=true;
      if(sample.t<when&&count>=2&&minY>top)clear=true;
    }
    for(const [name,wait] of Object.entries({
      repeat:!repeated,
      prior:clear&&!repeated&&!lower,
      wide:broad&&!repeated&&!lower,
      confirm:!lower&&!repeated
    }))result[name]=wait?answers.measuredPlus:answers.allPlus;
    return result;
  };
}
