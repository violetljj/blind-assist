// Causal close-rate alignment over 24 x 48 compact samples. A decision
// always anchors to a local maximum in the *current* frame. No synthesized
// scene points, target labels, pose program, learned class or nominal speed.
import {cell,tiles} from './crop.mjs';
const {start,cols,bins}=tiles;
const per=299792458*1e-7*.25/2,step=Math.tan(Math.PI/8)/4;
const cm=cell.map(z=>per/Math.hypot(1,(z%8-3.5)*step,(3.5-(z>>3))*step));
const bound=(x,low,high)=>Math.max(low,Math.min(high,x));
export const variants=['local','sweep','tight','wide','steady','singleFrame','faint'];
const subspace=(t,a)=>[t-1,t+1].some(j=>a[j]>a[t]);

// Transform the matched count sum to roughly stabilise shot-noise variance.
// Clip bright returns in neighbouring cells so one reflector cannot certify
// a whole row. The centre estimate is made from unfiltered counts.
function profile(tile,bg){
  const q=new Float32Array(tile.length);
  const a=Math.sqrt(bg*28*28/156+.375);
  for(let i=0;i<tile.length;i+=bins){
    for(let j=i+3;j<i+bins-3;j++){
      const m=8*tile[j]+6*(tile[j-1]+tile[j+1])+3*(tile[j-2]+tile[j+2])+tile[j-3]+tile[j+3];
      q[j]=2*(Math.sqrt(m*28/156+.375)-a);
    }
  }
  return q;
}
function centre(k,r,c,bg){
  let sum=0,mass=0,n=0;
  for(let j=-4;j<=4;j++){
    const a=c[k+j],m=Math.max(0,a-bg);
    sum+=m;mass+=j*m;n+=a;
  }
  if(sum<=0||n<=9*bg)return null;
  const d=start+(k%bins)+.5+mass/sum;
  if(d*per<25)return null;
  return [cell[r],Math.fround(d*cm[r]),Math.fround(n-9*bg)];
}

export function stripe({slots,exposure}){
  const lag=cell.map(z=>slots?(3-slots[z])*(exposure+1)*.001:0);
  const memory=[];
  function sample(row,q,d){
    if(row<0||row>=cell.length)return -Infinity;
    const idx=Math.floor(d/cm[row])-start;
    return idx<3||idx>=bins-3?-Infinity:q[row*bins+idx];
  }
  function strength(y,q,i,x,side,n,speed,dt,slope){
    const h=y+i*cols;
    if(h<0||h>=cell.length)return null;
    let sum=0,edge=-Infinity,second=-Infinity;
    for(let j=0;j<n;j++){
      const row=h+j*side;
      const d=x+speed*(dt+lag[row]-lag[y])+slope*j;
      const p=sample(row,q,d);
      if(!Number.isFinite(p))return null;
      if(j===0)edge=p;
      else if(j===1)second=p;
      sum+=bound(p,-2.5,4.6);
    }
    return {sum,edge,second};
  }
  return ({t,depth,tile,ambient:bg})=>{
    if(!tile||tile.length!==bins*cell.length||!Number.isFinite(t)||!(bg>=0)||
       depth?.length!==64||memory.length&&t<=memory[0].t)throw Error('Bad compact stream');
    const q=profile(tile,bg);
    const out=Object.fromEntries(variants.map(k=>[k,[]]));
    const dt=memory.map(a=>t-a.t);
    for(let y=0;y<cell.length;y++){
      const original=depth[cell[y]];
      const picks=variants.map(()=>null),power=variants.map(()=>0);
      for(let i=4;i<bins-4;i++){
        const k=y*bins+i,own=q[k];
        if(own<1.65||subspace(k,q)||own===q[k-1])continue;
        const current=centre(k,y,tile,bg);
        if(!current||original&&original-current[1]<60)continue;
        const x=(start+i+.5)*cm[y];
        let local=0,history=0,tight=0,wide=0,solo=0,timeScore=0,light=0;
        for(const side of [-1,1]){
          const max=Math.min(4,side===1?cols-y%cols:y%cols+1);
          for(let n=2;n<=max;n++){
            // A single fixed depth slice handles the current readout skew.
            const now=strength(y,q,0,x,side,n,120,0,0);
            if(!now||now.second<.7)continue;
            const first=now.sum/Math.sqrt(n);
            if(own>=2.65&&now.second>=1.5)local=Math.max(local,first);
            if(own>=(bg<1?2.65:3.15)&&now.second>=2)solo=Math.max(solo,first);
            if(own>=2.25&&now.second>=1.75)light=Math.max(light,first);
            if(first<2.75||!dt.length)continue;
            for(const speed of [85,120,155]){
              let sum=now.sum,end=Math.min(own,4.6),joins=0;
              for(let j=0;j<dt.length&&dt[j]<=.36;j++){
                let best=null;
                // Earlier range samples of a horizontal object can be one
                // row higher or lower. Choose ONE location per distinct frame.
                for(const shift of [0,1,-1]){
                  const a=strength(y,memory[j].q,shift,x,side,n,speed,dt[j],0);
                  if(!a)continue;
                  const score=a.sum-(shift===0?0:.55);
                  if(!best||score>best.score)best={...a,score};
                }
                if(!best||best.score<.45*Math.sqrt(n))break;
                end+=bound(best.edge,-2,4.6);
                sum+=best.score;
                joins+=+(best.second>.8&&best.edge>.8);
                const time=j+2,pooled=sum/Math.sqrt(n*time),border=end/Math.sqrt(time);
                if(own>=2&&border>=3.2&&joins>0)history=Math.max(history,pooled);
                if(own>=2.4&&border>=3.85&&joins>0)tight=Math.max(tight,pooled);
                if(border>=2.55&&joins>0)wide=Math.max(wide,pooled);
                if(joins===time-1&&first>=3.25&&now.second>=1.4&&own>=2.55&&border>=4.15)
                  timeScore=Math.max(timeScore,pooled);
              }
            }
          }
        }
        const votes=[local/5.95,Math.max(local/5.95,history/6.4),
          Math.max(local/6.12,tight/6.8),Math.max(local/5.7,wide/6.1),
          Math.max(solo/(bg<1?5.7:6.35),timeScore/(bg<1?6.75:7.65)),
          solo/(bg<1?5.7:6.35),bg<1?Math.max(light/5.45,history/6.75):solo/6.35];
        for(let a=0;a<votes.length;a++)if(votes[a]>=1){
          const rank=votes[a]+Math.min(own,6)*.07;
          if(rank>power[a]){picks[a]=current;power[a]=rank}
        }
      }
      for(let a=0;a<picks.length;a++)if(picks[a])out[variants[a]].push(...picks[a]);
    }
    memory.unshift({t,q});
    if(memory.length>4)memory.pop();
    return out;
  };
}
