// Causal silhouette reader: only grey pixels, measured orientation and
// packet clocks reach this module. No script, marker, mask or body motion.
import {fixture,frame} from '../filament/marker-camera.mjs';
import {view} from './silhouette-camera.mjs';

const {w:W,h:H,f:F}=view;
const STEP=.015,N=121,EPS=1e-8;
const scan=Float64Array.from({length:N},(_,i)=>Math.tan((i-60)*STEP));
function grey(a,u,v){
  if(!(u>=0&&v>=0&&u<W-1&&v<H-1))return NaN;
  const x=u|0,y=v|0,p=x+W*y,r=u-x,s=v-y;
  return (1-s)*(a[p]+r*(a[p+1]-a[p]))+s*(a[p+W]+r*(a[p+W+1]-a[p+W]));
}

// Sweep a fan of rays around the expected direction to the skull, correcting
// for current chest orientation. Each pair votes for the bisector of the
// two contour bearings. No assumed skin colour or contrast polarity.
export function edges({pixels,orientation},prior={}){
  if(!(pixels instanceof Uint8Array)||pixels.length!==W*H||
    !['roll','pitch','yaw'].every(k=>Number.isFinite(orientation?.[k])))
    throw Error('Bad grey camera packet');
  const {axes:[r,h,d],c}=frame(orientation);
  const dy=fixture.headY-c[1],dz=-c[2],dist=Math.hypot(dy,dz);
  const a=new Float64Array(N),grad=new Float64Array(N),votes=[];
  for(let row=0;row<13;row++){
    const q=-.11+.025*row,y=(dy+q*dz)/dist,z=(dz-q*dy)/dist;
    const R=y*r[1]+z*r[2],U=y*h[1]+z*h[2],D=y*d[1]+z*d[2];
    for(let i=0;i<N;i++){
      const x=scan[i],scale=F/(D+x*d[0]);
      a[i]=scale>0?grey(pixels,(W-1)/2+scale*(R+x*r[0]),(H-1)/2-scale*(U+x*h[0])):NaN;
    }
    for(let i=2;i<N-2;i++)grad[i]=(a[i+1]+a[i+2]-a[i-1]-a[i-2])*.5;
    let best=null;
    for(let i=2;i<N-30;i++){
      const s=Math.abs(grad[i]);
      if(!(s>=17)||s<Math.abs(grad[i-1])||s<=Math.abs(grad[i+1]))continue;
      if(prior.sign&&Math.sign(grad[i])!==prior.sign)continue;
      for(let j=i+28;j<=i+59&&j<N-2;j++){
        const t=Math.abs(grad[j]);
        if(!(t>=17)||t<Math.abs(grad[j-1])||t<=Math.abs(grad[j+1])||grad[i]*grad[j]>=0)continue;
        const angle=((i+j)/2-60)*STEP;
        if(Math.abs(angle)>.505)continue;
        if(prior.cm!==undefined&&Math.abs(c[0]+dist*Math.tan(angle)-prior.cm)>prior.travel)
          continue;
        const span=(j-i)*STEP;
        const error=span-(prior.span??.635)*Math.cos(angle);
        if(Math.abs(error)>.145)continue;
        const strength=Math.min(s,t,70)/(1+42*error**2);
        if(!best||strength>best.strength)
          best={angle,strength,span,sign:Math.sign(grad[i])};
      }
    }
    if(best)votes.push(best);
  }
  if(votes.length<5)return null;
  let best=null;
  for(const a of votes){
    let score=0,total=0,n=0,width=0;
    for(const b of votes)if(a.sign===b.sign&&Math.abs(b.angle-a.angle)<=.055){
      score+=b.strength;total+=b.angle*b.strength;width+=b.span*b.strength;n++;
    }
    if(n>=5&&(!best||score>best.score))
      best={score,n,angle:total/score,sign:a.sign,span:width/score};
  }
  return best?{cm:c[0]+dist*Math.tan(best.angle),rows:best.n,sign:best.sign,span:best.span,
    contrast:best.score/best.n}:null;
}

// Start at rest. A missed anchor only removes the initial bias correction.
export function receiver(zero=[]){
  const starts=zero.map(p=>edges(p)).filter(x=>x&&Math.abs(x.cm)<4.5);
  const z=starts.map(x=>x.cm).sort((a,b)=>a-b);
  const anchor=z.length<3?null:(z[z.length>>1]+z[(z.length-1)>>1])*.5;
  const prior={};
  if(anchor!==null){
    const balance=starts.reduce((s,x)=>s+x.sign,0);
    if(Math.abs(balance)>=3)prior.sign=Math.sign(balance);
    prior.span=starts.reduce((s,x)=>s+x.span,0)/z.length;
  }
  let prev=-Infinity,latest=-Infinity,seen=-Infinity,cm=0;
  function tick(now,packet=null){
    if(!Number.isFinite(now)||now<0||now<=prev)throw Error('Bad camera clock');
    if(packet){
      const {t,arrival}=packet;
      if(!Number.isFinite(t)||!Number.isFinite(arrival)||t<0||t<=latest||arrival<t||arrival>now+EPS)
        throw Error('Early or repeated camera packet');
      if(t-seen<.25){
        prior.cm=cm+(anchor??0);
        prior.travel=1.5+65*(t-seen);
      }else delete prior.cm;
      let estimate=edges(packet,prior);
      // Switching from a dark ceiling to a bright one can reverse the
      // foreground polarity. Require a stronger arc to override startup.
      if(!estimate&&prior.sign){
        const alt=edges(packet,{...prior,sign:-prior.sign});
        if(alt&&alt.rows>=10&&alt.contrast>31)estimate=alt;
      }
      latest=t;
      if(estimate&&now-t<=13/60+EPS){
        cm=Math.max(-13,Math.min(13,estimate.cm-(anchor??0)));
        seen=t;
      }
    }
    prev=now;
    const age=now-seen,ok=age<=13/60+EPS;
    const weight=ok?1:Math.max(0,(.5-age)/(.5-13/60));
    return {cm:weight>0?weight*cm:0,ok,age:seen<0?null:age};
  }
  return {tick,anchor};
}
