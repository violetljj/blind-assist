// Preserve the old paths. Vary only spatial support of the extra alert.
// Horizontal position matters especially at the end of a suspended rod.
import {context} from './guards.mjs';
import {tracks} from './tracks.mjs';
export function aperture({width=.65,height=.95,padding=0,shape='ellipse',surface='clear'}={}){
  return (p,f,hits)=>hits.filter(hit=>{
    const [x,y]=hit.source;
    const u=Math.abs(x-p.x-p.lean)/10,v=Math.abs(y-f.views[0].y-27.5)/13.5;
    const r=shape==='box'?Math.max(u/width,v/height):Math.hypot(u/width,v/height);
    if(r>1)return false;
    const {layer,near}=context(p,f,hit);
    if(surface==='clear'&&near||surface==='sparse'&&layer>=3)return false;
    if(padding&&Math.hypot(u,v)>.65){
      // An extra point near the side must have simultaneous inward support.
      const dx=Math.abs(x-p.x-p.lean);
      const neighbour=hits.some(b=>b!==hit&&Math.abs(b.source[2]-hit.source[2])<=padding&&
        Math.abs(b.source[1]-y)<12&&Math.abs(b.source[0]-p.x-p.lean)<dx);
      if(!neighbour)return false;
    }
    return true;
  });
}
export function makeTrack({frames=3,threshold=5.4,spread=40,...gate}={}){
  return {make:p=>tracks(p,{frames,threshold,spread}),filter:aperture(gate),zone:'within'};
}
