// Small deterministic development fixture. No moving-body labels or
// algorithm decisions. Compare reports at 15 Hz on the same counted photons.
import {createWeak,mergeWeak} from './weak.mjs';
import {createOptical,project} from '../sweep/optical.mjs';
import {profiles,slotLag} from '../sweep/acquisition.mjs';
import {isDeepStrictEqual as equal} from 'node:util';

const modes=['primary','low','line','track','window'];
const cases=['empty','wall','rod','backed'];
const totals=()=>({trials:0,frames:0,any:0,by150:0,by110:0,early:0,
  extra:0,bad:0,offDepth:0,fringe:0,emptyOnly:0});
const d=(a,b,size)=>Math.max(0,Math.abs(a-b)-size/2);
const near=([x,y,s],b,limit=6)=>Math.hypot(d(x,b.x,b.w),d(y,b.y,b.h),d(s,b.s,b.d))<=limit;
const keys=()=>Object.fromEntries(modes.map(m=>[m,totals()]));

export function fixture(families=cases,check=true){
  const start=performance.now();
  const groups=Object.fromEntries(families.map(c=>[c,keys()]));
  let replays=0;
  for(let i=0;i<24;i++)for(const family of families){
    const target=family==='rod'||family==='backed';
    const behind=family==='wall'||family==='backed';
    const rod={x:(i%2?1:-1)*(i%4<2?10:36),y:29+i%3,s:251.5,w:82,h:[1,2,3,2][i%4],d:3,
      rho:[.04,.08][(i>>2)%2]};
    const panel={x:0,y:0,s:352,w:420,h:420,d:4,rho:.65};
    const objects=[...(target?[rod]:[]),...(behind?[panel]:[])];
    const cfg={...profiles.field,quality:true,dual:true,noise:true,
      seed:38761+127*i,ambient:[4,18,60][Math.floor(i/8)]};
    const baseline=check&&createOptical(cfg,objects),sense=createWeak(cfg,objects);
    const pose=t=>({t,x:0,y:0,s:t*120,pitch:6+1.25*Math.sin(t*12+i),roll:1.5*Math.sin(t*6),yaw:0});
    const once=Object.fromEntries(modes.map(m=>[m,{far:0,bad:false}]));
    for(let j=0;j<24;j++){
      const c=pose(j/15);
      const samples=[0,1,2,3].flatMap(k=>[5,3,1].map(a=>pose(c.t-slotLag(k,12)-a*.002)));
      const raw=sense(c,j,samples),{weak,...ordinary}=raw;
      if(check&&!equal(ordinary,baseline(c,j,samples)))throw Error('Primary mismatch');
      replays++;
      for(const m of modes){
        const out=m==='primary'?ordinary:mergeWeak(raw,m);
        const pts=project(out,c).points;
        const bucket=groups[family][m],seen=once[m];
        bucket.frames++;
        if(target&&pts.some(p=>near(p,rod)))seen.far=Math.max(seen.far,250-c.s);
        const unsupported=pts.filter(p=>!objects.some(o=>near(p,o)));
        if(unsupported.length){
          seen.bad=true;
          bucket.extra++;
          if(unsupported.length===pts.length)bucket.emptyOnly++;
          if(unsupported.some(p=>!objects.some(o=>d(p[2],o.s,o.d)<=6)))bucket.offDepth++;
          else bucket.fringe++;
        }
      }
    }
    for(const m of modes){
      const {far,bad}=once[m],b=groups[family][m];
      b.trials++;b.any+=+(far>0);b.by150+=+(far>=150);b.by110+=+(far>=110);
      b.early+=far;b.bad+=+bad;
    }
  }
  return {groups,replays,check,ms:performance.now()-start};
}

if(import.meta.main)console.log(JSON.stringify(fixture()));
