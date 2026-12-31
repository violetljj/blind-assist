// All coordinates in cm. A probe displaces the measuring origin, not the person.
export const bodies = [[44,170],[52,178]];
export const probes = [0,-8,8].flatMap(y=>[0,-5,5,-10,10].map(x=>[x,y]));
const displacements = [0,-4,4,-8,8,-12,12,-16,16,-20,20];
export const poses = Array.from({length:7},(_,i)=>i*4).flatMap(y=>displacements.map(x=>[x,y]));
export const bits = n=>n.toString(2).padStart(2,'0');

export function reward([c,h,w],[width,height],[x,lower]){
  if (Math.abs(c-x)*2+width>=w || height-lower>=h) return 0;
  return 100-Math.abs(x)*.5-1.5*lower;
}

export function grid(){
  const doors=[];
  for (const w of [58,64,70]) for(let c=-20;c<=20;c+=2)
    for(let h=155;h<=185;h+=3) doors.push([c,h,w]);
  return doors;
}

export function random(seed){
  let x=seed>>>0;
  return ()=>{ x=(Math.imul(1664525,x)+1013904223)>>>0; return x/4294967296 };
}

export function sample(seed,n,narrow=false){
  const r=random(seed);
  return Array.from({length:n},(_,i)=>[40*r()-20,155+30*r(),narrow?57:i%2?61:67]);
}

export function measure([c,h,w],[x,y]){
  return [w/2-c+x,w/2+c-x,h-170-y];
}

// Discrete winner only. Negative distances mean the probe is already outside.
export function encoder(design){
  const {kind,p}=design;
  if(kind==='none') return ()=>0;
  if(kind==='bands') return (l,r)=> {
    const x=(r-l)/2;
    return x < -p[0] ? 0 : x<0 ? 1 : x<p[0] ? 2 : 3;
  };
  if(kind==='axes') return (l,r,t)=>2*Number(r-l>=2*p[0])+Number(t>=p[1]);
  if(kind==='edge') return (l,r,t)=>{
    const a=l-p[0],b=r-p[0],d=t-p[1];
    if(Math.min(a,b,d)>p[2])return 0;
    return a<=b && a<=d ? 1 : b<=d ? 2 : 3;
  };
  if(kind!=='net'||p.length!==52)throw Error('Bad codebook');
  // 3 inputs + bias, 6 hidden units, 4 outputs. No clock, previous calls or body.
  return (l,r,t)=>{
    l=(l-32)/20; r=(r-32)/20; t/=15;
    let a=p[48],b=p[49],c=p[50],d=p[51];
    for(let i=0;i<24;i+=4){
      const v=Math.tanh(l*p[i]+r*p[i+1]+t*p[i+2]+p[i+3]);
      a+=v*p[24+i]; b+=v*p[25+i]; c+=v*p[26+i]; d+=v*p[27+i];
    }
    const m=Math.max(a,b,c,d);
    return a===m?0:b===m?1:c===m?2:3;
  };
}

export function readAt(send,door,k){
  const n=send(...measure(door,probes[k]));
  if(!Number.isInteger(n)||n<0||n>3)throw Error('Invalid two-bit packet');
  return n;
}

// The actor has no access to geometry. A probe depends only on the first symbol
// and a body-specific policy. The second symbol alone completes its look-up.
export function act(user,first,second){
  return second===undefined ? user.ask[first] : user.pose[4*first+second];
}

export function play(send,user,door,flip=0,perm=[0,1,2,3]){
  const a=perm[readAt(send,door,0)]^(flip>>2);
  const k=act(user,a);
  const b=user.single?a:perm[readAt(send,door,k)]^(flip&3);
  return {a,k,b,id:act(user,a,b)};
}
