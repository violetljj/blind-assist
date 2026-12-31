// A weak point next to a broad measured surface may extend an overhead
// structure or a side edge into the head corridor. Restrict only additions.
export function context(p,f,{source:q}){
  const view=f.views[0];
  let layer=0,high=0,near=0;
  const span=Math.max(6,.108*(q[2]-view.s));
  for(const [x,y,z] of f.points){
    if(Math.abs(z-q[2])>17)continue;
    layer++;
    if(Math.abs(x-q[0])>1.55*span||Math.abs(y-q[1])>1.55*span)continue;
    near++;
    if(y>q[1]+.45*span)high++;
  }
  const dy=q[1]-(view.y+27.5),dx=q[0]-p.x-p.lean;
  const radius=Math.hypot(dx/10,dy/13.5);
  return {layer,high,near,radius,time:(q[2]-p.s-11*Math.sqrt(Math.max(0,1-radius*radius)))/p.rate};
}

export function guard(check){
  return (p,f,hits)=>hits.filter(hit=>check(context(p,f,hit)));
}

export const sparse=guard(r=>r.layer<3);
export const clear=guard(r=>!r.near);
export const below=guard(r=>!r.high);
export const early=guard(r=>r.time>=.55);
export const narrow=guard(r=>r.radius<=.60);
export const safeSpan=guard(r=>r.layer<3&&r.radius<=.65);
export const sparseEarly=guard(r=>r.layer<3&&r.time>=.55);
