// A pure grayscale extractor. One row-major, 8-bit QVGA image is the ONLY
// input. Neither branch selects a best pair. The geometric receiver rejects
// the entire observation unless exactly two candidates survive.
const W=320,H=240;
function validate(image){
  if(!(image instanceof Uint8Array)||image.length!==W*H)throw Error('Expected 320x240 gray8');
}

// Simple bright components with deterministic full-frame flood fill.
// Workspace is reused. This comparison needs a 1-byte label map and a
// 4-byte queue entry per pixel. The ring extractor does not use this queue.
export function thresholdReader(){
  const seen=new Uint8Array(W*H),stack=new Int32Array(W*H);
  return a=>{
    validate(a);
    seen.fill(0);
    const out=[];
    for(let p=0;p<a.length;p++){
      if(a[p]<190||seen[p])continue;
      let n=0,i=0,x=0,y=0,left=W,right=0,top=H,bottom=0;
      seen[p]=1;
      stack[n++]=p;
      while(i<n){
        const q=stack[i++],u=q%W,v=q/W|0;
        x+=u+.5;y+=v+.5;
        left=Math.min(u,left);right=Math.max(u,right);
        top=Math.min(v,top);bottom=Math.max(v,bottom);
        if(u&&a[q-1]>=190&&!seen[q-1]){seen[q-1]=1;stack[n++]=q-1}
        if(u<W-1&&a[q+1]>=190&&!seen[q+1]){seen[q+1]=1;stack[n++]=q+1}
        if(v&&a[q-W]>=190&&!seen[q-W]){seen[q-W]=1;stack[n++]=q-W}
        if(v<H-1&&a[q+W]>=190&&!seen[q+W]){seen[q+W]=1;stack[n++]=q+W}
      }
      if(n>=6&&n<=85&&right-left<13&&bottom-top<13)out.push([x/n,y/n]);
    }
    return out;
  };
}

function octagon(r){
  const d=Math.round(r/Math.SQRT2);
  return [r,-r,r*W,-r*W,d*W+d,d*W-d,-d*W+d,-d*W-d];
}
const near=octagon(4),far=octagon(5),edge=octagon(8);

function refine(a,x,y,rim){
  const p=y*W+x;
  let sum=0,dx=0,dy=0,support=0;
  const cut=(a[p]+rim)*.5;
  for(let j=-4;j<=4;j++){
    const q=p+j*W;
    for(let i=-4;i<=4;i++){
      if(i*i+j*j>20)continue;
      const weight=a[q+i]-cut;
      if(weight<=0)continue;
      support++;sum+=weight;dx+=weight*i;dy+=weight*j;
    }
  }
  if(support<6||support>55)return null;
  return [x+.5+dx/sum,y+.5+dy/sum];
}

// A high-contrast disc on a dark backing. Reject likely glare without
// memorising marker positions or accepting an extra competing blob.
export function extractSpots(a){
  return readRings(a,true);
}
export function meanRim(a){
  return readRings(a,false);
}
function readRings(a,guard){
  validate(a);
  const out=[];
  for(let y=8;y<H-8;y++){
    for(let x=8;x<W-8;x++){
      const p=y*W+x,c=a[p];
      if(c<67||c-a[p-4]<28||c-a[p+4]<28||c-a[p-4*W]<28||c-a[p+4*W]<28)continue;
      let ring=0,outer=0,weak=0,returning=0;
      for(let k=0;k<8;k++){
        const b=Math.min(a[p+near[k]],a[p+far[k]]);
        weak+=b>c-26;
        ring+=b;
        outer+=a[p+edge[k]];
        returning+=a[p+edge[k]]-b>18;
      }
      const rim=ring/8,contrast=c-rim;
      if(weak>1||rim>92||outer/8-rim<13||contrast<43)continue;
      // A true backing creates a trough then a brighter surrounding
      // surface across the circle. A bright edge often tricks the mean.
      if(guard&&returning<6)continue;
      const point=refine(a,x,y,rim);
      if(!point)continue;
      const [u,v]=point;
      const prior=out.find(t=>(t[0]-u)**2+(t[1]-v)**2<=36);
      const score=contrast-12*((x+.5-u)**2+(y+.5-v)**2);
      if(!prior)out.push([u,v,score]);
      else if(prior[2]<score){prior[0]=u;prior[1]=v;prior[2]=score}
    }
  }
  return out.map(([u,v])=>[u,v]);
}
