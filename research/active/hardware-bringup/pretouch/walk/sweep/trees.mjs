// Synthetic fit. A score is a ranking signal, not a calibrated safety probability.
export function probability(trees,inputs){
  let z=0;
  for(let node of trees){
    while(typeof node!=='number'){
      const [j,t]=node;
      node=node[Math.fround(inputs[j])<=t?2:3];
    }
    z+=node;
  }
  return 1/(1+Math.exp(-z));
}
