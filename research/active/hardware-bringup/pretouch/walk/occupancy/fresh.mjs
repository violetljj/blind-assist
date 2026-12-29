// Development check only: do not pass metadata or boxes to a policy.
// One tuple per pair: stature (cm), speed (cm/s), target front plane S (cm).
const catalog=[
  ['悬空细杆',     [179,112,229], [162,135,257], [174, 99,242], [186,123,281]],
  ['横跨低梁',     [168,126,267], [173, 96,221], [181,115,238], [160,139,284]],
  ['窄吊牌',       [183,107,227], [166,128,249], [175, 91,275], [171,118,236]],
  ['肩侧凸箱',     [188,103,260], [173,120,246], [179, 95,225], [161,135,281]],
  ['横移过垂板',   [180,121,251], [174, 94,228], [165,132,277], [186,116,265]],
  ['低头过深檐',   [166,134,263], [184,112,224], [178,127,252], [173, 93,238]],
  ['细杆与亮背板', [171,103,246], [181,117,264], [167,136,225], [177, 92,276]],
  ['横移过窄架',   [164,123,263], [176,107,237], [183,135,282], [171, 94,251]],
  ['同深双悬臂',   [168,125,236], [187, 98,254], [176,135,283], [163,112,222]],
  ['错层双侧箱',   [171, 91,229], [184,129,275], [178,106,252], [166,119,268]],
  ['前板遮后杆',   [182,128,273], [162, 96,242], [175,114,264], [168,139,287]],
  ['门楣与双吊牌', [164,106,227], [183,120,258], [173,133,277], [177, 93,243]]
];

function make(k,variant,positive){
  const [family,...rows]=catalog[k];
  const [height,speed,F]=rows[variant];
  const a=(...v)=>v[variant];
  const side=(k%2?1:-1)*a(1,-1,1,-1);
  const gap=(inside,outside)=>positive?inside:outside;
  const scene=[];
  let motion='straight';
  const target=(x,y,w,h,d)=>scene.push({id:'target',name:family,x,y,w,h,d,s:F+d/2});
  const fixed=(id,name,x,y,w,h,d,front,rho)=>scene.push({id,name,x,y,w,h,d,s:front+d/2,rho});
  // tip is in the target-side frame; positive means outside the starting midline.
  const arm=(tip,y,w,h,d)=>target(side*(tip+w/2),y,w,h,d);
  const H=height;
  switch(k){
    case 0:
      arm(gap(a(6,4,8,2),a(16,12,21,14)),H-a(11,15,14,9),
        a(98,84,76,106),a(3,1,4,2),a(2,6,4,8));
      break;
    case 1:{
      const h=a(16,8,20,12);
      const lip=H+gap(a(-3,-8,-6,-2),a(4,11,7,15));
      target(a(-15,2,9,-7),lip+h/2,a(188,246,206,232),h,a(18,40,28,54));
      break;
    }
    case 2:
      arm(gap(a(8,6,3,5),a(13,22,17,12)),H+a(1,7,-1,4),
        a(4,8,6,10),a(36,48,42,40),a(6,12,4,8));
      break;
    case 3:
      arm(gap(a(19,24,17,21),a(33,29,40,31)),H-a(42,37,45,40),
        a(82,72,98,104),a(14,20,16,10),a(38,24,50,20));
      break;
    case 4:{
      const x=a(15,21,13,18);
      motion=[{s:a(16,21,20,17),x:-side*a(5,9,6,4)},{s:a(61,77,76,82),x:side*x}];
      arm(x+gap(a(22,18,20,15),a(29,36,32,41)),H-a(5,9,3,7),
        a(54,66,48,62),a(66,56,62,70),a(10,18,8,14));
      break;
    }
    case 5:{
      const duck=a(10,16,12,8),h=a(14,18,8,16);
      motion=[{s:a(37,44,60,26),duck}];
      const lip=H-duck+gap(a(-7,-2,-4,-9),a(14,5,8,3));
      arm(-a(24,14,20,11),lip+h/2,a(102,138,128,116),h,a(84,118,104,132));
      break;
    }
    case 6:
      arm(gap(a(4,7,3,6),a(12,18,14,22)),H-a(8,13,16,10),
        a(88,94,104,76),a(2,4,1,3),a(8,4,6,2));
      fixed('back','高位背板',a(-16,2,8,-6),H+21,232,28,6,a(436,421,463,442),.85);
      break;
    case 7:{
      const x=a(15,12,17,20),lean=a(3,6,4,2);
      motion=[{s:20,x:side*a(6,10,7,9)},{s:a(65,73,69,87),x:-side*x,lean:side*lean}];
      arm(lean-x+gap(a(8,3,6,5),a(14,18,12,23)),H-a(10,14,16,12),
        a(6,10,4,8),a(12,8,6,10),a(44,58,28,36));
      break;
    }
    case 8:{
      // A real opening between co-planar returns in the same rows.
      const y=H-a(11,14,16,13),h=a(8,12,6,4),d=a(14,6,8,12);
      arm(gap(a(4,8,6,2),a(12,18,15,22)),y,74,h,d);
      fixed('other','另一悬臂',-side*(a(13,16,12,18)+37),y,74,h,d,F,.48);
      break;
    }
    case 9:{
      const y=H-a(39,42,37,44);
      arm(gap(a(23,19,18,21),a(30,40,33,29)),y,62,18,a(12,20,18,10));
      fixed('other','错层凸箱',-side*(a(32,30,37,28)+35),y,70,20,14,
        F+a(-35,42,25,-39),.60);
      break;
    }
    case 10:
      // A safe, nearer panel obscures part of the rod, not its entire tip.
      arm(gap(a(3,7,6,8),a(16,20,12,15)),H-a(12,14,10,16),
        76,a(4,2,6,3),a(8,4,6,2));
      fixed('near','前挡板',side*(a(12,14,13,11)+23),H-18,46,16,6,
        F-a(54,41,66,48),.70);
      break;
    case 11:{
      // The head passes under a lintel and between two narrow signs.
      const drift=a(7,-10,-6,8),w=a(6,8,4,10);
      motion=[{s:a(45,33,52,39),x:side*drift}];
      arm(drift+gap(a(7,4,8,5),a(18,12,15,21)),H-11,w,20,6);
      fixed('other','另一吊牌',side*(drift-a(14,18,16,12)-w/2),H-11,w,20,6,F,.32);
      fixed('top','高门楣',0,H+20,174,12,12,F,.52);
      break;
    }
  }
  return {family,variant,positive,group:k<8?'transfer':'gap',spec:{scene,motion,cfg:{height,speed}}};
}

export const fresh=catalog.flatMap((_,k)=>[0,1,2,3].flatMap(j=>
  [true,false].map(positive=>make(k,j,positive)))).map((r,id)=>({id,...r}));
