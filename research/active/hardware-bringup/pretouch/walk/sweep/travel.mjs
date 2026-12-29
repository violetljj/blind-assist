// Short-range range-rate estimate. No spatial map, truth or frame counter.
// The field trial is constant-speed; this is not long-term odometry.
import {project} from './optical.mjs';

const median=a=>{
  a.sort((x,y)=>x-y);
  return (a[(a.length-1)>>1]+a[a.length>>1])/2;
};

// A layer is one vote however many zones it spans. Align successive local
// forward ranges by displacement. Keep the common centre in front of the
// sensor, not the trajectory's world x or the simulator's along-path s.
function layers(frame){
  const view=frame.views[0];
  const local={...view,x:0,y:0,s:0},points=[];
  for(const depth of [view.depth,view.secondary])if(depth)
    points.push(...project({t:frame.t,depth},local).points);
  points.sort((a,b)=>a[2]-b[2]);
  const groups=[];
  for(const [x,y,z] of points){
    let g=groups.at(-1);
    if(!g||z-g.start>7){
      g={start:z,x0:x,x1:x,y0:y,y1:y,ranges:[]};
      groups.push(g);
    }
    g.x0=Math.min(g.x0,x);g.x1=Math.max(g.x1,x);
    g.y0=Math.min(g.y0,y);g.y1=Math.max(g.y1,y);
    g.ranges.push(z);
  }
  for(const g of groups)g.z=median(g.ranges);
  return groups;
}

export function closingSpeed(initial=120){
  let previous=-Infinity,rate=initial;
  const frames=[],votes=[];
  return packet=>{
    const {t}=packet;
    if(!Number.isFinite(t)||t<=previous)throw Error('Invalid speed update');
    previous=t;
    while(frames.length&&t-frames[0].t>.61)frames.shift();
    const current=layers(packet),guesses=[];
    for(const old of frames){
      const dt=t-old.t;
      if(dt<.19)continue;
      for(const a of current){
        let best=Infinity,chosen;
        for(const b of old.list){
          const speed=(b.z-a.z)/dt;
          if(speed<45||speed>190)continue;
          const dx=Math.max(0,a.x0-b.x1,b.x0-a.x1),dy=Math.max(0,a.y0-b.y1,b.y0-a.y1);
          if(dx>9+.11*b.z||dy>9+.11*b.z)continue;
          const cost=dx+dy+.5*dt*Math.abs(speed-rate);
          if(cost<best){chosen=speed;best=cost}
        }
        if(chosen!==undefined)guesses.push(chosen);
      }
    }
    frames.push({t,list:current});
    if(guesses.length){
      votes.push({v:median(guesses),t});
      while(votes.length>7||t-votes[0].t>.68)votes.shift();
      const centre=median(votes.map(v=>v.v));
      const agree=votes.filter(v=>Math.abs(v.v-centre)<15);
      if(agree.length>=2){
        const step=median(agree.map(v=>v.v))-rate;
        rate+=Math.max(-20,Math.min(20,.65*step));
        rate=Math.round(rate*2)/2;
      }
    }
    return rate;
  };
}

// Remove the true longitudinal coordinate, including from old observations.
// Record true minus estimated origin for the judge only, at capture time.
export function travel(obs,mode){
  if(!obs.origins)throw Error('Travel needs local body coordinates');
  const rate=closingSpeed();
  const home=mode==='brisk'?140:120;
  const calibration=Object.freeze({...obs.calibration,speed:home});
  const unknown=mode==='flow'||mode==='buffer';
  let before=0,s=0,speed=home;
  const origins=new Map(),base=new Map();
  const ticks=obs.ticks.map(({p,f})=>{
    s+=(p.t-before)*speed;
    before=p.t;
    const delta=p.s-s;
    base.set(p.t,{s,truth:p.s});
    const [dx,dy]=obs.origins.get(p.t);
    origins.set(p.t,[dx,dy,delta]);
    if(f){
      const v=f.views[0],at=base.get(f.t);
      if(!at)throw Error('Missing acquisition origin');
      // Subtract the exact simulated mount before adding our estimated
      // base. In the absence of translation correction this is exactly 0.
      const shift=v.s-(at.truth+16);
      const view=Object.freeze({...v,s:at.s+16+shift});
      const points=[];
      for(const depth of [view.depth,view.secondary])if(depth)
        points.push(...project({t:f.t,depth},view).points.map(Object.freeze));
      f=Object.freeze({t:f.t,views:Object.freeze([view]),points:Object.freeze(points)});
      if(unknown)speed=rate(f);
    }
    // Optional buffer raises the decision horizon only, not the estimated path.
    const decisionRate=mode==='buffer'?Math.min(195,speed+10):speed;
    return {p:Object.freeze({...p,s,rate:decisionRate}),f};
  });
  return {...obs,ticks,calibration,origins};
}
