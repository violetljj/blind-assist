// Experimental short extension for a visible endpoint after a valid pair.
// Camera side only. No pose, route, truth, identity, seed or future samples.
import {fixture as f,frame,turn} from './marker-camera.mjs';
import {locate,markerReceiver} from './marker.mjs';
import {bridge} from './bridge.mjs';

const EPS=1e-8;
function points({spots,orientation}){
  const {axes,c}=frame(orientation);
  const out=[];
  for(const [u,v] of spots){
    const [x,y,z]=turn(axes,[(u-f.w/2)/f.f,(f.h/2-v)/f.f,1]);
    if(y<=.35)return [];
    const r=(f.headY-c[1])/y;
    out.push([c[0]+r*x,c[2]+r*z]);
  }
  return out;
}

// Singletons do not determine yaw. Keep the last two-point heading fixed
// for at most 600 ms. They can never renew the timestamp of a pair.
export function oneSpot(zero){
  const base=markerReceiver(zero),fade=bridge('fade');
  let pair=null,single=null;
  function tick(now,packet=null){
    const sample=base.tick(now,packet);
    const old=fade(now,sample).cm;
    if(packet){
      const {t,spots}=packet,x=locate(packet);
      single=null;
      if(x!==null&&now-t<=13/60+EPS){
        pair={t,cm:x-(base.anchor??0),ends:points(packet)};
      }else if(pair&&spots.length===1&&now-pair.t<=.60+EPS){
        const [p]=points(packet);
        if(p){
          const [a,b]=pair.ends.map(([u,v])=>({dx:p[0]-u,dz:p[1]-v}))
            .sort((a,b)=>Math.abs(a.dx)-Math.abs(b.dx));
          const cm=pair.cm+a.dx;
          if(Math.abs(a.dx)<=5&&Math.abs(b.dx)>=8&&Math.abs(a.dz)<=2.5&&Math.abs(cm)<=13)
            single={t,cm};
        }
      }
    }
    const used=!!(!sample.ok&&single&&now-single.t<=.15+EPS&&now-pair.t<=.60+EPS);
    return {cm:used?single.cm:old,used,fade:old};
  }
  return {tick,anchor:base.anchor};
}

export function replay({zero,packets},n){
  const {tick,anchor}=oneSpot(zero);
  let cursor=0;
  const out=Array.from({length:n},(_,i)=>{
    const now=i/60,p=packets[cursor];
    return tick(now,p&&p.arrival<=now+EPS?packets[cursor++]:null);
  });
  return {anchor,out};
}
