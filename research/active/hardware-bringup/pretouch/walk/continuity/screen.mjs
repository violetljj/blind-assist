import {tracks} from './tracks.mjs';
import {pooling} from './pooling.mjs';
import {sparse,clear,below,early,narrow,safeSpan,sparseEarly} from './guards.mjs';

export const sources=['tracks','pooling','guards'];
const track=(threshold=5.4,frames=3)=>p=>tracks(p,{frames,threshold});
function joint(p){
  const a=tracks(p,{frames:3}),b=pooling(p,{frames:3});
  return packet=>{
    const x=a(packet),y=b(packet),list=[];
    for(let i=0;i<x.length;i+=3)for(let j=0;j<y.length;j+=3)
      if(x[i]===y[j]&&Math.abs(x[i+1]-y[j+1])<=8)list.push(x[i],x[i+1],x[i+2]);
    return list;
  };
}
export const channels={
  t3:{make:track()},wide:{make:track(),zone:'within'},
  strong:{make:track(5.9)},strict:{make:track(6.4)},soft:{make:track(5.0)},
  sparse:{make:track(),filter:sparse},below:{make:track(),filter:below},
  clear:{make:track(),filter:clear},early:{make:track(),filter:early},
  narrow:{make:track(),filter:narrow},span:{make:track(),filter:safeSpan},
  front:{make:track(),filter:sparseEarly},joint:{make:joint},jointWide:{make:joint,zone:'within'},
  horizon:{make:track(5.4,6)},softClean:{make:track(5.0),filter:clear},
  strongClean:{make:track(5.9),filter:clear},twoClean:{make:track(5.4,2),filter:clear},
  poolClean:{make:p=>pooling(p,{frames:3}),filter:clear}
};
