// An additive path only. A measured weak maximum can request an alert when
// the main predictor is quiet. It cannot re-rank primary returns, change
// speed or take a tick away from an existing alert.
import {basis} from '../sweep/optical.mjs';
import {body} from '../../model.mjs';

const step=Math.tan(Math.PI/8)/4;
export function positions(f,triples){
  if(!f||!triples||triples.length%3!==0)throw Error('Expected measured triples');
  const v=f.views[0],seen=new Set(),out=[];
  for(let i=0;i<triples.length;i+=3){
    const z=triples[i],d=triples[i+1],net=triples[i+2];
    if(!Number.isInteger(z)||z<0||z>=64||seen.has(z)||!(d>0&&d<=400)||
       !(net>0&&Number.isFinite(net)))throw Error('Bad weak lobe');
    seen.add(z);
    if(v.depth[z]&&v.depth[z]-d<60-1e-4)continue;
    const a=v.centres?.[z]??v,[R,U,F]=basis(a);
    const u=(z%8-3.5)*step,h=(3.5-(z>>3))*step;
    const source=[a.x,a.y,a.s].map((s,j)=>s+d*(u*R[j]+h*U[j]+F[j]));
    out.push({z,d,net,source});
  }
  return out;
}

export function separated(depth,other,signal){
  const extra=[];
  for(let z=0;z<64;z++)if(other[z]&&depth[z]-other[z]>=60)
    extra.push(z,other[z],signal[z]);
  return extra;
}

export const guards=Object.freeze({centre:.72,within:1,margin:1.18});
export function supplement(cfg,{zone='within',hz=15}={}){
  if(!Object.hasOwn(guards,zone)||!(hz>=6&&hz<=15))throw Error('Bad extra guard');
  const head=body(cfg.height,0).find(a=>a.id==='head');
  const hold=Math.min(.15,1/hz),limit=guards[zone];
  let current=null,last=-Infinity,delivered=-Infinity;
  return (p,f,answer,list=[])=>{
    if(!(p.t>last))throw Error('Repeated tick');
    last=p.t;
    const x=p.x+p.lean,y=head.p[1]-p.duck;
    if(f){
      if(f.t<=delivered||f.t>p.t-cfg.delay/1000+1e-8)throw Error('Unreleased or repeated frame');
      delivered=f.t;
      current=null;
      let score=-Infinity;
      for(const {source,net} of list){
        const dx=(source[0]-x)/head.r[0],dy=(source[1]-y)/head.r[1],r=Math.hypot(dx,dy);
        const front=source[2]-p.s-head.r[2]*Math.sqrt(Math.max(0,1-r*r));
        const time=front/(p.rate??cfg.speed);
        if(!(r<=limit&&time>=0&&time<=1.4))continue;
        const rank=1-r+.05*Math.log1p(net)-.1*time;
        if(rank>score){
          score=rank;
          current={x,y,t:p.t,request:{left:dx<=0?.52:0,right:dx>=0?.52:0,
            source,part:'head',captured:f.t}};
        }
      }
    }else if(list.length)throw Error('Lobe without frame');
    if(Math.max(answer.left,answer.right)>=.45)return answer;
    if(current&&p.t-current.t<hold-1e-8&&Math.hypot(x-current.x,y-current.y)<3)
      return current.request;
    return answer;
  };
}
