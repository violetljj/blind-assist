// Synthetic *physical* pose driver, never a sensor packet. Axes and positive
// rotations follow sweep/optical.basis. Units cm, seconds and degrees.
export function random(seed){
  let x=seed|0;
  return ()=>{
    x=(x+0x6d2b79f5)|0;
    let z=Math.imul(x^(x>>>15),1|x);
    z^=z+Math.imul(z^(z>>>7),61|z);
    return ((z^(z>>>14))>>>0)/4294967296;
  };
}
export const kinds=Object.freeze(['hinge','mixed','slide','counter']);
const couple={hinge:1,mixed:.6,slide:0,counter:-.4};
const ramp=v=>{
  v=Math.max(0,Math.min(1,v));
  return v*v*(3-2*v);
};

export function gait(poses,seed,kind='mixed'){
  if(!kinds.includes(kind)||!Number.isInteger(seed))throw Error('Bad movement');
  const r=random(seed^0x363819ca),reach=17+9*r(),yaw=(r()<.5?1:-1)*(15+15*r());
  const pitch=(r()<.5?1:-1)*(3+9*r()),start=.18+.85*r(),hold=.28+.64*r();
  const omega=2*Math.PI*(.42+r()*.36),phase=2*Math.PI*r(),disturb=1+2*r();
  let last=-Infinity;
  return poses.map(p=>{
    const {t,lean}=p;
    if(!(t>last)||!Number.isFinite(lean)||Math.abs(lean)>13)throw Error('Invalid motion track');
    last=t;
    const q=t-start,w=ramp(q/.5)*ramp((1+hold-q)/.5),a=ramp(t/.55);
    return {...p,
      roll:-Math.asin(couple[kind]*lean/reach)*180/Math.PI+disturb*a*Math.sin(omega*t+phase),
      yaw:yaw*w+2*a*Math.sin(omega*t),
      pitch:pitch*ramp((q+.13)/.6)*ramp((1.08+hold-q)/.54)+1.5*a*Math.cos(omega*t+phase)};
  });
}
