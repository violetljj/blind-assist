// Counterfactual: what if firmware returned one lower-confidence range for
// otherwise empty zones? No bins or intensities participate in association.
// A range in the simulation's [3.5,5) interval is NOT a vendor status code.
export function uncertain({slots,exposure}){
  const lag=Array.from(slots,k=>(3-k)*(exposure+1)*.001);
  let last=-Infinity,prior=null;
  return ({t,depth,candidates})=>{
    if(!(Number.isFinite(t)&&t>last)||depth?.length!==64||!candidates||
       candidates.length%3)throw Error('Bad provisional packet');
    const dt=t-last,raw=depth.slice(),paired=[],witness=[],either=[];
    for(let j=0;j<candidates.length;j+=3){
      const z=candidates[j],d=candidates[j+1];
      if(!Number.isInteger(z)||z<0||z>=64||raw[z]||!(d>0&&d<=400))
        throw Error('Invalid provisional range');
      raw[z]=d;
    }
    for(let j=0;j<candidates.length;j+=3){
      const z=candidates[j],d=raw[z],row=Math.floor(z/8),col=z%8;
      function adjacent(k){
        return Math.floor(k/8)===row&&raw[k]>0&&
          Math.abs(d-raw[k]-120*(lag[z]-lag[k]))<=10;
      }
      const near=adjacent(z-1)||adjacent(z+1);
      let seen=false;
      if(prior&&dt<=.19){
        for(let i=Math.max(0,row-1);i<=Math.min(7,row+1);i++){
          for(let h=Math.max(0,col-1);h<=Math.min(7,col+1);h++){
            const k=8*i+h;
            if(prior[k]&&Math.abs(prior[k]-d-120*(dt+lag[k]-lag[z]))<=9)seen=true;
          }
        }
      }
      const record=dest=>dest.push(z,d,1);
      if(near)record(paired);
      if(seen)record(witness);
      if(seen||near)record(either);
    }
    prior=raw;last=t;
    return {paired,witness,either};
  };
}
