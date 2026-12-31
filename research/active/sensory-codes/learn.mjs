import {poses,probes,encoder,measure,random,reward} from './world.mjs';

const A=poses.length,K=probes.length;
function best(scores,offset){
  let choice=0;
  for(let a=1;a<A;a++)if(scores[offset+a]>scores[offset+choice])choice=a;
  return choice;
}

// Complete finite simulator rollouts. Omit terminal zeros in this cache.
// Only rewards enter the user's action values. Bin support is independent
// of the terminal action, so a sum and a conditional mean give the same argmax.
function trials(doors,body){
  const row=[0],good=[],mass=new Int32Array(A);
  for(const door of doors){
    poses.forEach((pose,a)=>{
      const v=reward(door,body,pose);
      if(v){good.push(a,v);mass[a]+=v}
    });
    row.push(good.length);
  }
  return {row:new Uint32Array(row),data:new Int32Array(good),fallback:best(mass,0)};
}

export function laboratory(doors,people){
  const n=doors.length;
  const rewards=people.map(b=>trials(doors,b));
  const samples=probes.map(probe=>doors.map(door=>measure(door,probe)));
  const packet=probes.map(()=>new Uint8Array(n));
  const sums=new Int32Array(16*A),counts=new Uint32Array(16);

  function learn({row,data,fallback},mode){
    const values=new Int32Array(4).fill(-1),ask=[0,0,0,0],pose=Array(16).fill(fallback);
    const choice=new Int32Array(16),base=new Int32Array(4);
    let max=-1;
    for(let k=0;k<(mode==='one'?1:K);k++){
      sums.fill(0);counts.fill(0);
      const first=packet[0],second=packet[k];
      for(let i=0;i<n;i++){
        const ab=first[i]*4+second[i];
        counts[ab]++;
        const p=ab*A;
        for(let j=row[i];j<row[i+1];j+=2)sums[p+data[j]]+=data[j+1];
      }
      // Unseen second observation backs off to the policy for the first.
      // If the first was absent too, use the unconditional training optimum.
      for(let ab=0;ab<16;ab++){
        choice[ab]=counts[ab]?best(sums,ab*A):base[ab>>2];
      }
      if(k===0){
        for(let a=0;a<4;a++)base[a]=counts[5*a]?choice[5*a]:fallback;
        // Even the repeated center probe may disagree under channel noise.
        for(let ab=0;ab<16;ab++)if(!counts[ab])choice[ab]=base[ab>>2];
      }
      let total=0;
      for(let a=0;a<4;a++){
        let sum=0;
        for(let ab=4*a;ab<4*a+4;ab++)sum+=sums[ab*A+choice[ab]];
        if(mode!=='fixed'&&sum>values[a]){
          values[a]=sum;ask[a]=k;
          for(let ab=4*a;ab<4*a+4;ab++)pose[ab]=choice[ab];
        }
        total+=sum;
      }
      // One shared second position for all first symbols, per body type.
      if(mode==='fixed'&&total>max){
        max=total;ask.fill(k);pose.splice(0,16,...choice);
      }
    }
    return {ask,pose,single:mode==='one',value:mode==='fixed'?max:values.reduce((s,x)=>s+x,0)};
  }

  return (design,mode='active')=>{
    const send=encoder(design);
    for(let k=0;k<(mode==='one'?1:K);k++){
      const input=samples[k],out=packet[k];
      for(let i=0;i<n;i++){
        const v=input[i];out[i]=send(v[0],v[1],v[2]);
      }
    }
    const users=rewards.map(cache=>learn(cache,mode));
    return {design,mode,users,train:users.reduce((s,u)=>s+u.value,0)/(n*people.length)};
  };
}

export function evolve(fit,seed,generations=32,batch=32){
  const r=random(seed);
  const normal=()=>Math.sqrt(-2*Math.log(1-r()))*Math.cos(2*Math.PI*r());
  let elite=[];
  const curve=[];
  for(let t=0;t<generations;t++){
    const pool=elite.slice();
    for(let j=0;j<batch;j++){
      const parent=elite[Math.floor(r()*elite.length)];
      const sigma=.035+.87*r()**3;
      const p=!parent||j===0?Array.from({length:52},normal):
        parent.design.p.map(x=>r()<.67?x+sigma*normal():x);
      pool.push(fit({kind:'net',p}));
    }
    pool.sort((a,b)=>b.train-a.train);
    elite=pool.slice(0,6);curve.push(elite[0].train);
  }
  return {...elite[0],seed,curve};
}

export function manual(fit){
  const trials=[{kind:'none',p:[]}];
  for(let i=2;i<=18;i++)trials.push({kind:'bands',p:[i]});
  for(let x=-10;x<=10;x+=2)for(let t=-12;t<=12;t+=2)trials.push({kind:'axes',p:[x,t]});
  for(const width of [22,24,26])for(let y=-10;y<=12;y+=2)
    for(let a=-4;a<=12;a+=2)trials.push({kind:'edge',p:[width,y,a]});
  const top={};
  for(const d of trials){
    const row=fit(d);
    if(!top[d.kind]||row.train>top[d.kind].train)top[d.kind]=row;
  }
  return top;
}
