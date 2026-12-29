// Optional output adapter, after the raw decision. This expresses onset
// requests only. Durations and intervals are uncalibrated simulation values.
const EPS=1e-8;
export const width=5/60,period=24/60,spacing=7/60;
export const styles=['rising','periodic','tracked','change','renew'];
const quiet=Object.freeze({left:0,right:0,source:null,captured:null,part:null});

export function pulser(style='tracked'){
  if(!styles.includes(style))throw Error('Unknown pulse style');
  let before=-Infinity,last=-Infinity,done=false;
  const recent=[];
  return (t,answer)=>{
    if(!Number.isFinite(t)||t<=before)throw Error('Bad pulse clock');
    before=t;
    const level=Math.max(answer.left,answer.right);
    if(!(level>=0&&level<=1))throw Error('Bad risk');
    if(level<.45){done=false;return quiet}
    const q=answer.source;
    if(!q||q.length!==3||!q.every(Number.isFinite))throw Error('Missing support');
    if(t-last<spacing-EPS)return quiet;
    if(style==='rising'&&done)return quiet;
    if(style==='periodic'&&t-last<period-EPS)return quiet;
    if(['tracked','change','renew'].includes(style)){
      while(recent.length&&t-recent[0].t>=period-EPS)recent.shift();
      const same=recent.find(({x,y,s,part})=>Math.abs(s-q[2])<=10&&
        (style==='tracked'||part===answer.part)&&Math.hypot(x-q[0],y-q[1])<=(style==='tracked'?21:10));
      if(same&&(style!=='renew'||same.repeated))return quiet;
      if(same)recent.splice(recent.indexOf(same),1);
      recent.push({t,x:q[0],y:q[1],s:q[2],part:answer.part,repeated:!!same});
    }
    last=t;
    done=true;
    return answer;
  };
}
