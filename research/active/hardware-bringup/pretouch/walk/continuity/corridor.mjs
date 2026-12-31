// Close to midline, allow a present tracked return. Near a lateral tip,
// require evidence of the same slice to persist or reach farther inward.
// Keep state per decoder instance; repeated heads can query a frame.
import {tracks} from './tracks.mjs';
import {context} from './guards.mjs';

function inward(q,hits,center){
  return hits.some(({source:b})=>b!==q&&Math.abs(b[0]-center)<Math.abs(q[0]-center)&&
    Math.abs(b[2]-q[2])<=16&&Math.abs(b[1]-q[1])<12);
}
function repeats([x,y,s],prev,center,strong){
  return prev.some(({source:b})=>Math.abs(b[2]-s)<8&&Math.abs(b[1]-y)<11&&
    Math.abs(b[0]-x)<12&&(!strong||Math.abs(b[0]-center)<8));
}
export function corridor({frames=3,threshold=5.4,spread=40,inner=.65,
  width=1,height=.65,mode='either',strong=false}={}){
  // Link each immutable delivered depth array to its predecessor. This
  // avoids advancing state twice if several head policies read the same tick.
  const adjacent=new WeakMap();
  function make(profile){
    const update=tracks(profile,{frames,threshold,spread});
    let last=null;
    return packet=>{
      const current={t:packet.t,hits:[]};
      adjacent.set(packet.depth,{current,previous:last&&packet.t-last.t<=.125?last:null});
      last=current;
      return update(packet);
    };
  }
  function filter(p,f,hits){
    const view=f.views[0],key=view.depth;
    const {current,previous}=adjacent.get(key);
    current.hits=hits;
    const prev=previous?.hits??[],center=p.x+p.lean;
    return hits.filter(hit=>{
      const {near,radius}=context(p,f,hit);
      if(near)return false;
      if(radius<=inner)return true;
      const q=hit.source;
      if(Math.hypot((q[0]-center)/(10*width),(q[1]-view.y-27.5)/(13.5*height))>1)return false;
      if(mode==='open')return true;
      if(mode!=='repeat'&&inward(q,hits,center))return true;
      return mode!=='inward'&&repeats(q,prev,center,strong);
    });
  }
  return {make,filter,zone:'within'};
}
