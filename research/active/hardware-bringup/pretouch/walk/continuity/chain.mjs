// Pure streaming boundary. Forward position is estimated by the old
// receiver. There is no geometry, labelled surface, true speed or seed.
import {compactReader,layouts} from '../filament/transport.mjs';
import {positions,supplement} from '../filament/supplement.mjs';
import {headReader} from '../filament/flow.mjs';

const level=x=>Math.max(x.left,x.right);
export function readout(profile,plugins){
  const prior=compactReader(profile,layouts.trim);
  const names=Object.keys(plugins);
  if(profile.hz!==10||profile.mount!=='chest')throw Error('10 Hz chest only');
  let last=-Infinity;
  return (p,f,counts,ambient)=>{
    if(!f||!(f.t>last)||f.t+.066>p.t+1e-8||counts?.length!==576)
      throw Error('Missing, early or repeated compact frame');
    const {pitch,yaw,roll,s,depth}=f.views[0];
    const input={t:f.t,counts,ambient,depth,attitude:{pitch,yaw,roll},
      pose:{s,rate:p.rate,x:p.x,duck:p.duck}};
    const out={trim:positions(f,prior(input))};
    for(const name of names){
      const triples=plugins[name](input);
      if(!triples||triples.length%3)throw Error('Invalid peak array');
      for(let i=0;i<triples.length;i+=3){
        const z=triples[i];
        if(z%8<1||z%8>6||z<9||z>30)throw Error('Outside the sampled window');
      }
      out[name]=positions(f,triples);
    }
    last=f.t;
    return out;
  };
}

// One instance per head stream. Compute the old result only once per tick,
// then compare candidate additions under exactly the same old decision.
export function layers(cfg,model){
  const core=headReader(cfg,model,['D']);
  const base=supplement(cfg,{zone:'centre',hz:10});
  let prev=null,current,answer,old,promise,offset;
  return function branch(name,{zone='centre',filter}={}){
    const extra=name==='trim'?null:supplement(cfg,{zone,hz:10});
    return (p,frame,cm)=>{
      const f=frame?.main??null;
      if(p!==prev){
        if(prev&&p.t<=prev.t)throw Error('Noncausal decision clock');
        prev=p;offset=cm;
        current=cm?{...p,lean:cm}:p;
        answer=core('D',cm,p,f);
        old=base(current,f,answer,frame?.hits.trim);
        promise=level(old)>=.45;
      }else if(cm!==offset)throw Error('Shared stream changed its head estimate');
      if(!extra)return old;
      const hits=frame?.hits[name];
      const result=extra(current,f,old,filter&&f?filter(current,f,hits):hits);
      if(promise&&result!==old)throw Error('New path displaced an existing alert');
      return result;
    };
  };
}
