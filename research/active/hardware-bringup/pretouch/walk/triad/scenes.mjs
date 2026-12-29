// Pairs have the same speed, body, pose targets and background. Only ONE
// target coordinate changes, never a hidden choice of future motion.
// Distances in centimetres, speed in cm/s; F is the front face, not centre.
const families=[
  ['悬空细杆',     [167, 97,217], [181,125,253], [184,104,263], [172,132,234]],
  ['横跨低梁',     [179,119,245], [164, 92,228], [174,137,279], [187,109,243]],
  ['窄吊牌',       [169,105,268], [182,136,239], [177, 94,233], [162,121,259]],
  ['肩侧凸箱',     [165,131,231], [176,108,269], [181,113,249], [170, 96,273]],
  ['横移过垂板',   [177,102,264], [163,126,287], [184,134,274], [169,111,258]],
  ['低头过深檐',   [171, 97,227], [180,122,243], [165,107,216], [176,129,239]],
  ['细杆与亮背板', [178,114,223], [166,137,247], [185, 99,236], [173,117,217]],
  ['横移过窄架',   [181,128,278], [168,104,253], [174,115,261], [163,138,287]]
];

function make(k,j,positive){
  const [name,...settings]=families[k];
  const [H,speed,F]=settings[j];
  const a=(...xs)=>xs[j];
  // Mirror sides across variants; vary both gap and overlap between splits.
  const side=a(1,-1,-1,1)*(k%2===0?1:-1);
  const dist=positive?a(5,8,7,3):a(13,23,19,12);
  const shoulder=positive?a(20,23,24,18):a(30,42,36,28);
  let motion='straight';
  const box=(x,y,w,h,d)=>({id:'target',name,x,y,s:F+d/2,w,h,d});
  const arm=(tip,y,h,d,half=48)=>box(side*(tip+half),y,half*2,h,d);
  const scene=[];
  switch(k){
    case 0:
      scene.push(arm(dist,H-a(13,16,11,16),a(1,3,2,4),a(4,6,4,2)));
      break;
    case 1:{
      const bottom=H+(positive?a(-7,-2,-4,-10):a(6,16,13,3));
      const h=a(12,18,14,8);
      scene.push(box(a(-8,13,-11,4),bottom+h/2,226,h,a(32,20,48,26)));
      break;
    }
    case 2:{
      const w=a(6,10,8,4);
      scene.push(box(side*(dist+w/2),H+a(3,6,4,0),w,a(42,44,50,34),a(8,4,6,10)));
      break;
    }
    case 3:
      scene.push(arm(shoulder,H-a(38,41,36,43),a(16,12,20,14),a(24,44,34,16)));
      break;
    case 4:{
      // Lateral movement changes viewpoint while the static panel approaches.
      const x=a(18,13,22,17),gap=positive?a(16,19,17,20):a(31,38,35,29);
      motion=[{s:29,x:-side*7},{s:a(73,95,79,88),x:side*x}];
      scene.push(arm(x+gap,H-a(4,6,3,8),a(62,60,66,56),a(8,14,6,12),29));
      break;
    }
    case 5:{
      const duck=a(11,15,13,9),h=a(12,10,18,14);
      motion=[{s:a(46,51,30,43),duck}];
      const lip=H-duck+(positive?a(-4,-9,-6,-2):a(12,3,6,14));
      scene.push(arm(-a(18,9,13,22),lip+h/2,h,a(102,88,126,110),66));
      break;
    }
    case 6:{
      scene.push(arm(dist,H-a(9,11,8,10),a(4,2,3,1),a(6,2,4,4)));
      // Backdrop is ABOVE the route: can reflect in the same zone as the
      // thin bar, but is never a second collision even past the 4 m window.
      scene.push({id:'back',name:'高位背板',x:a(7,-13,11,-4),y:H+24,
        s:a(432,451,445,426),w:246,h:32,d:4,rho:.85});
      break;
    }
    case 7:{
      // Move across the target's line of sight and hold the final offset.
      const shift=a(14,18,11,20),lean=a(4,2,5,3);
      motion=[{s:22,x:side*9},{s:a(84,71,86,75),x:-side*shift,lean:side*lean}];
      const w=a(8,4,10,6);
      scene.push(box(side*(dist+w/2-shift+lean),H-a(12,10,15,13),w,a(9,6,11,7),a(60,30,48,22)));
      break;
    }
  }
  return {family:name,split:j<2?'tune':'check',variant:j%2,positive,spec:{scene,motion,cfg:{speed,height:H}}};
}

export const scenes=families.flatMap((_,k)=>[0,1,2,3].flatMap(j=>
  [true,false].map(positive=>make(k,j,positive)))).map((s,id)=>({id,...s}));
