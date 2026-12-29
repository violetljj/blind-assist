// Geometric development check, not training data. Nothing here enters a policy.
// cm, cm/s. All S positions in construction denote the FRONT of a solid.
const families=[
  '悬空细杆','横跨低梁','窄吊牌','肩侧凸箱','横移过垂板','低头过深檐','细杆与亮背板','横移过窄架',
  '同深双悬臂','错层双侧箱','前板遮后杆','门楣与双吊牌',
  '穿插三侧障','分段低檐','前后叠影细杆','门楣侧杆与远挡'
];

// Separate deterministic streams for the scene table and each pair. Draw
// without replacement where all six variants should exercise different values.
function draw(key){
  let state=Math.imul(0x9e3779b9,key+197);
  const integer=(lo,hi)=>{
    state^=state<<13;state^=state>>>17;state^=state<<5;
    return lo+Math.floor((state>>>0)/4294967296*(hi-lo+1));
  };
  function shuffle(items){
    for(let j=items.length-1;j>0;j--){
      const k=integer(0,j);
      [items[j],items[k]]=[items[k],items[j]];
    }
    return items;
  }
  const range=(a,b)=>shuffle(Array.from({length:b-a+1},(_,i)=>i+a));
  return {integer,shuffle,range};
}

function table(family,k){
  const {range,shuffle}=draw(200+k);
  const heights=range(159,187),speeds=range(90,141);
  const fronts=k===5?range(222,260):k>=10?range(250,294):k===4||k===7?range(251,290):range(218,287);
  const sides=shuffle([1,1,1,-1,-1,-1]);
  // Head half-width 10, shoulders extend to 26 at maximum width.
  const enter=shuffle([1,3,4,6,7,8]),clear=shuffle([12,13,15,17,20,24]);
  const above=shuffle([3,5,7,9,13,17]),below=shuffle([2,3,5,7,9,12]);
  return sides.flatMap((side,j)=>{
    const {integer:r}=draw(6*k+j);
    const even=(a,b)=>2*r(a/2,b/2);
    // Rotate this family's speeds to avoid reusing two old straight walks.
    const height=heights[j],speed=speeds[k===9?(j+1)%6:j],F=fronts[j];
    const hit=enter[j]+r(-1,0),miss=clear[j]+r(-1,1);
    const down=below[j]+r(0,1),up=Math.min(above[j]+r(-1,1),201-height);
    let motion='straight',X=0,H=height;
    if(k===4||k===7||k===12){
      X=(k===4?1:-1)*side*r(11,19);
      const lean=k===7?side*r(2,6):0;
      motion=[{s:r(13,26),x:-Math.sign(X)*r(4,9)},{s:r(50,68),x:X,lean}];
      X+=lean; // for #7 only, offsets below are relative to the final head
    }else if(k===5||k===13){
      X=side*r(-8,9);
      const duck=r(7,16);
      motion=[{s:r(21,49),duck,x:X}];
      H-=duck;
    }else if(k===11||k>=14||(![6,10].includes(k)&&r(0,2)===1)){
      X=side*r(-10,10)||6;
      motion=[{s:r(22,52),x:X}];
    }
    const fixed=[];
    const box=(id,name,front,x,y,w,h,d)=>({id,name,s:front+d/2,x,y,w,h,d});
    const add=(id,name,rho,...args)=>fixed.push({...box(id,name,...args),rho});
    // Draw once for the PAIR. The clear pass changes only target[axis].
    let obstacle,axis='x',delta=side*(miss-hit);
    const arm=(tip,y,w,h,d)=>{
      obstacle=box('target',family,F,X+side*(tip+w/2),y,w,h,d);
    };
    const lip=(x,w,h,d)=>{
      obstacle=box('target',family,F,X+x,H-down+h/2,w,h,d);
      axis='y';delta=down+up;
    };
    const shoulder=()=>16+hit;
    const sideBox=(id,name,front,sign,gap,y,w,h,d,rho)=>{
      add(id,name,rho,front,X+sign*(gap+w/2),y,w,h,d);
    };
    const gray=()=>r(20,75)/100;
    switch(k){
      case 0:
        arm(hit,H-r(9,17),even(62,116),r(1,4),even(2,10));
        break;
      case 1:
        lip(r(-19,17),even(164,252),even(8,18),even(16,46));
        break;
      case 2:
        arm(hit,H+r(-2,6),even(4,10),even(40,48),even(4,12));
        break;
      case 3:
        arm(shoulder(),H-r(34,45),even(48,96),even(12,24),even(16,50));
        break;
      case 4:
        arm(shoulder(),H-r(6,13),even(44,74),even(66,78),even(6,18));
        break;
      case 5:
        lip(side*r(18,32),even(104,148),even(10,18),even(76,126));
        break;
      case 6:
        arm(hit,H-r(8,15),even(70,98),r(1,4),even(2,8));
        add('back','高位亮板',.86,r(411,467),r(-18,16),H+21,even(162,236),28,6);
        break;
      case 7:
        arm(hit,H-r(10,16),even(4,10),even(6,14),even(24,68));
        break;
      case 8:{
        const y=H-r(10,16),h=even(4,12),d=even(6,14);
        arm(hit,y,even(52,92),h,d);
        sideBox('other','另一悬臂',F,-side,r(14,21),y,even(52,92),h,d,gray());
        break;
      }
      case 9:{
        arm(shoulder(),H-r(34,43),even(44,84),even(12,24),even(10,26));
        const other=F+(j<3?-1:1)*r(20,52);
        sideBox('other','另一侧箱',other,-side,r(28,42),H-r(34,43),even(42,78),18,16,gray());
        break;
      }
      case 10:
        arm(hit,H-r(10,15),even(58,102),r(1,5),even(2,10));
        sideBox('near','近侧挡板',F-r(39,68),side,r(11,17),H-18,even(42,58),16,8,gray());
        break;
      case 11:
        arm(hit,H-12,even(4,12),20,even(4,10));
        sideBox('other','另一吊牌',F,-side,r(14,22),H-12,even(4,12),20,6,gray());
        add('top','高楣',gray(),F,X,H+20,even(114,198),14,14);
        break;
      case 12:
        // Alternating left/right shelf ends at three different ranges.
        arm(shoulder(),H-r(36,42),even(40,64),even(12,26),even(10,18));
        sideBox('near','前层隔板',F-r(40,66),-side,r(29,44),H-r(31,40),
          even(42,68),even(16,32),18,gray());
        sideBox('far','后层隔板',F+r(39,65),-side,r(28,38),H-r(34,46),
          even(48,72),even(12,34),16,gray());
        break;
      case 13:{
        // A short centre tile between two offset pieces; the openings are real.
        const w=even(14,40);
        lip(r(-4,4),w,even(4,12),even(14,40));
        sideBox('low','侧低檐',F-r(0,19),side,w/2+r(17,22),H-r(6,13),
          even(38,72),12,even(32,58),gray());
        sideBox('high','另一高檐',F+r(0,18),-side,w/2+r(17,25),H+r(6,14),
          even(48,78),8,even(20,56),gray());
        break;
      }
      case 14:
        // Thin ends on the SAME side, converging in direction but not depth.
        arm(hit,H-r(9,15),even(54,96),r(1,4),even(2,8));
        sideBox('near','近细杆',F-r(30,61),side,r(12,19),H-r(16,21),
          even(52,78),r(1,4),even(2,8),gray());
        sideBox('far','远细杆',F+r(36,70),side,r(11,21),H-r(4,10),
          even(46,86),r(1,4),even(2,8),gray());
        break;
      case 15:{
        // The nearer way is clear; only a deeper short panel may hit a shoulder.
        const near=F-r(47,77);
        arm(shoulder(),H-r(28,34),even(8,24),even(30,52),even(8,26));
        add('top','近门楣',gray(),near,X,H+r(14,18),even(142,208),12,12);
        sideBox('near','门边短杆',near,j%2?side:-side,r(12,21),H-r(11,17),
          even(34,66),r(2,6),even(6,16),gray());
        break;
      }
    }
    return [true,false].map(positive=>{
      const target={...obstacle};
      if(!positive)target[axis]+=delta;
      return {group:k<8?'transfer':k<12?'gap':'novel',family,variant:j,positive,
        spec:{scene:[target,...fixed.map(o=>({...o}))],
          motion:Array.isArray(motion)?motion.map(p=>({...p})):motion,cfg:{height,speed}}};
    });
  });
}

export const exam=families.flatMap(table).map((row,id)=>({id,...row}));
