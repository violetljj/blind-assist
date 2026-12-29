// Opaque round filament with spherical end caps. Coordinates in cm.
// Ellipsoid contact is only used for the explicitly constrained family
// in filament/wires.mjs, not arbitrary segments in the walk-2 schema.
export function capsule(a,b,radius,rho,id='target'){
  if(a?.length!==3||b?.length!==3||![...a,...b,radius,rho].every(Number.isFinite)||
     !(radius>0&&rho>0&&rho<=1))throw Error('Invalid filament');
  const delta=b.map((v,i)=>v-a[i]),length=Math.hypot(...delta);
  if(length<1e-6)throw Error('Zero length');
  const [x,y,s]=delta.map((v,i)=>a[i]+v/2);
  const [w,h,d]=delta.map(v=>Math.abs(v)+2*radius);
  const [u,v,k]=delta.map(n=>n/length);
  return {id,name:id,x,y,s,w,h,d,rho,segment:{a:[...a],u,v,k,length,radius}};
}

export function gap([x,y,z],{a,u,v,k,length,radius}){
  x-=a[0];y-=a[1];z-=a[2];
  const h=Math.max(0,Math.min(length,x*u+y*v+z*k));
  return Math.max(0,Math.hypot(x-u*h,y-v*h,z-k*h)-radius);
}

// Ray direction has unit length. The first incoming hit of the finite
// cylinder plus its two full spheres is the first hit of their union.
// sqrt(discriminant)/radius equals -dot(incidence, surface normal).
export function intersect(origin,dx,dy,dz,{a,u,v,k,length,radius}){
  const x=origin.x-a[0],y=origin.y-a[1],z=origin.s-a[2];
  const along=x*u+y*v+z*k,rate=dx*u+dy*v+dz*k;
  const proj=x*dx+y*dy+z*dz,base=x*x+y*y+z*z-radius*radius;
  const closest=Math.max(0,Math.min(length,along));
  if(base+closest*(closest-2*along)<=0)return {t:0,mu:0};
  let t=Infinity,mu=0;
  const A=1-rate*rate,B=proj-rate*along,C=base-along*along;
  const D=B*B-A*C;
  if(A>1e-12&&D>0){
    const s=Math.sqrt(D),first=(-B-s)/A,axial=along+rate*first;
    if(first>0&&axial>=0&&axial<=length){t=first;mu=s/radius}
  }
  for(let i=0;i<2;i++){
    const side=i*length,b=proj-rate*side;
    const d=b*b-(base+side*(side-2*along));
    if(d>0){
      const s=Math.sqrt(d),first=-b-s;
      if(first>0&&first<t){t=first;mu=s/radius}
    }
  }
  return Number.isFinite(t)?{t,mu:Math.min(1,mu)}:null;
}
