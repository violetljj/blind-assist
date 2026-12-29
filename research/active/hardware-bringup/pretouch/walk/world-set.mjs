// The laboratory is a visual reference frame, not sensor or collision geometry.
import * as T from 'three';

function texture(w,h,paint){
  const c=document.createElement('canvas');c.width=w;c.height=h;
  paint(c.getContext('2d'),w,h);
  const map=new T.CanvasTexture(c);
  map.colorSpace=T.SRGBColorSpace;map.anisotropy=4;
  return map;
}

function floorMap(length){
  // Draw in cm; use a single texture for the distance scales and the deck.
  const span=length+400;
  return texture(960,Math.min(4096,Math.round(span*2.5)),(ctx,w,h)=>{
    ctx.scale(w/384,h/span);ctx.translate(192,length+200);
    const rect=(x,y,a,b,c)=>{ctx.fillStyle=c;ctx.fillRect(x,y,a,b)};
    rect(-192,-length-200,384,span,'#21343c');
    for(let s=-200;s<length+200;s+=100){
      for(let x=-192;x<192;x+=48){
        rect(x,-s-100,48,100,'#152931');
        rect(x+.3,-s-99.7,47.4,99.4,(s/100+x/48)%2?'#283e46':'#273c45');
        for(const offset of [25,50,75])rect(x,-s-offset,48,.18,'#344e56');
        rect(x+24,-s-100,.18,100,'#344e56');
      }
      for(const dir of [-1,1]){
        ctx.save();ctx.scale(dir,1);
        rect(108,-s-100,4,100,'#13272e');
        rect(109,-s-100,1,100,'#67bdb2');
        rect(133,-s-100,10,100,'#102128');
        rect(135,-s-100,6,100,'#2e454e');
        rect(135,-s-92,6,8,'#698488');
        rect(143,-s-100,1,100,'#65828a');
        rect(144,-s-100,48,100,'#172b33');
        for(let j=0;j<10;j++){
          const n=j===0?9:j===5?6:3;
          rect(105-n,-s-j*10,n,j===0?.9:.5,'#72949c');
          rect(164,-s-j*10,19,4,'#273b43');
        }
        ctx.restore();
      }
      if(s<0||s>length)continue;
      for(const sign of [-1,1]){
        ctx.save();ctx.translate(sign*122,-s);ctx.rotate(-sign*Math.PI/2);
        ctx.font='bold 12px monospace';ctx.textBaseline='middle';ctx.textAlign='center';
        ctx.fillStyle='#a1c7c7';ctx.fillText(String(s/100).padStart(2,'0'),0,1);
        ctx.restore();
      }
      for(let j=0;j<2;j++){
        const y=-s-j*50;
        rect(-.55,y-28,1.1,14,'#4f8586');
        ctx.beginPath();ctx.moveTo(-5,y+3);ctx.lineTo(0,y-2);ctx.lineTo(5,y+3);
        ctx.strokeStyle='#72bdb6';ctx.lineWidth=1.3;ctx.stroke();
      }
      if(s===0||s===length){
        rect(-106,-s-1,212,2,'#79c8bd');
        for(let x=-105;x<105;x+=10)rect(x,-s+2,5,4,'#98cec5');
      }
    }
  });
}

function wallMap(){
  return texture(512,640,(ctx,w,h)=>{
    const sky=ctx.createLinearGradient(0,0,0,h);
    sky.addColorStop(0,'#0e1b23');sky.addColorStop(.6,'#1d343f');sky.addColorStop(1,'#11232b');
    ctx.fillStyle=sky;ctx.fillRect(0,0,w,h);
    ctx.fillStyle='#263e48';ctx.fillRect(3,0,3,h);
    for(const y of [185,228,459,555,619]){
      ctx.fillStyle='#0b1c22';ctx.fillRect(0,y,w,4);
      ctx.fillStyle='#25404a';ctx.fillRect(0,y+4,w,2);
    }
    ctx.fillStyle='#13242c';ctx.fillRect(442,0,70,h);
    ctx.fillStyle='#314952';ctx.fillRect(447,0,4,h);
    ctx.fillStyle='#415560';ctx.fillRect(491,0,3,h);
    for(const x of [37,273]){
      ctx.fillStyle='#152832';ctx.fillRect(x,262,151,161);
      ctx.fillStyle='#203641';ctx.fillRect(x+3,265,145,154);
      for(let y=368;y<404;y+=7){ctx.fillStyle='#2e4651';ctx.fillRect(x+15,y,108,2)}
    }
    ctx.fillStyle='#294453';ctx.fillRect(38,497,365,13);
    ctx.shadowColor='#7bdccc';ctx.shadowBlur=18;
    ctx.fillStyle='#547d85';ctx.fillRect(0,218,419,2);
    ctx.fillStyle='#7ac8c5';ctx.fillRect(40,501,55,4);
    ctx.fillStyle='#8dbec5';ctx.fillRect(42,196,305,7);
  });
}

function portal(name){
  const map=texture(1080,840,(ctx,w,h)=>{
    ctx.fillStyle='#192e38';ctx.fillRect(0,0,w,h);
    const panel=(x,y,dx,dy,fill)=>{
      ctx.fillStyle=fill;ctx.fillRect(x,y,dx,dy);
    };
    for(let i=0;i<20;i++){
      panel(0,i*42,w,4,'#0f222a');
      panel(0,i*42+4,w,2,'#29434e');
    }
    panel(209,235,662,605,'#0c1c23');
    panel(232,261,616,579,'#233a45');
    panel(249,280,582,560,'#19303a');
    for(let i=0;i<15;i++)panel(249,290+i*40,582,2,'#10252f');
    panel(537,282,6,558,'#091b23');
    for(const x of [221,853]){
      panel(x,275,5,555,'#44636a');
      ctx.shadowBlur=16;ctx.shadowColor='#67ffe2';
      panel(x,405,5,95,'#80dbce');ctx.shadowBlur=0;
    }
    panel(403,244,274,6,'#9fdeda');
    ctx.textAlign='center';ctx.font='bold 40px monospace';
    ctx.fillStyle='#80a5aa';ctx.fillText(name,540,207);
  });
  return new T.Mesh(new T.PlaneGeometry(540,420),new T.MeshBasicMaterial({map}));
}

function ceiling(length){
  const map=texture(648,384,(ctx,w,h)=>{
    ctx.fillStyle='#0e2028';ctx.fillRect(0,0,w,h);
    ctx.fillStyle='#253840';ctx.fillRect(0,8,w,24);
    for(const x of [67,566]){
      ctx.fillStyle='#28444d';ctx.fillRect(x,0,15,h);
      ctx.fillStyle='#bcf3ef';ctx.fillRect(x+3,46,9,313);
    }
    for(const x of [168,288,350,474]){
      ctx.fillStyle='#1d3641';ctx.fillRect(x,0,6,h);
    }
  });
  map.wrapT=T.RepeatWrapping;map.repeat.y=Math.round((length+600)/320);
  const mesh=new T.Mesh(new T.PlaneGeometry(540,length+600),new T.MeshBasicMaterial({map}));
  mesh.rotation.x=Math.PI/2;mesh.position.set(0,329,-length/2);
  return mesh;
}

export function studio(length){
  const room=new T.Group();
  const floor=new T.Mesh(new T.PlaneGeometry(384,length+400),
    new T.MeshStandardMaterial({map:floorMap(length),roughness:.85}));
  floor.rotation.x=-Math.PI/2;floor.position.set(0,0,-length/2);
  floor.receiveShadow=true;room.add(floor);
  const surround=new T.Mesh(new T.PlaneGeometry(6400,6400),
    new T.MeshStandardMaterial({color:0x12232d,roughness:.84}));
  surround.rotation.x=-Math.PI/2;surround.position.set(0,-.35,-length/2);
  room.add(surround);
  const panorama=wallMap();panorama.wrapS=T.RepeatWrapping;
  panorama.repeat.x=Math.max(1,Math.round((length+600)/310));
  const wall=new T.MeshBasicMaterial({map:panorama});
  // Single-sided walls disappear when an orbital camera goes outside the bay.
  for(const sign of [-1,1]){
    const panel=new T.Mesh(new T.PlaneGeometry(length+600,420),wall);
    panel.position.set(270*sign,209,-length/2);
    panel.rotation.y=-sign*Math.PI/2;
    room.add(panel);
  }
  const start=portal('A  /  START'),finish=portal('B  /  FINISH');
  start.rotation.y=Math.PI;start.position.set(0,209,300);
  finish.position.set(0,209,-length-300);
  room.add(start,finish,ceiling(length));
  return room;
}

// Shared atlas: the stripes on the long faces never protrude from the measured box.
export function padding(){
  const map=texture(512,128,(ctx,w,h)=>{
    ctx.fillStyle='#f99b3b';ctx.fillRect(0,0,w,h);
    for(const x of [0,w]){
      ctx.save();ctx.translate(x,0);if(x)ctx.scale(-1,1);
      ctx.fillStyle='#ffcc71';ctx.fillRect(0,0,11,h);
      ctx.beginPath();ctx.rect(15,0,56,h);ctx.clip();
      ctx.fillStyle='#282d32';
      for(let i=-64;i<94;i+=24){
        ctx.beginPath();ctx.moveTo(i,h);ctx.lineTo(i+13,h);
        ctx.lineTo(i+52,0);ctx.lineTo(i+39,0);ctx.closePath();ctx.fill();
      }
      ctx.restore();
    }
    ctx.fillStyle='#ffc56c';ctx.fillRect(0,0,w,4);ctx.fillRect(0,h-4,w,4);
    ctx.fillStyle='#c87832';ctx.fillRect(80,104,352,2);
    for(let i=0;i<=24;i++){
      ctx.fillRect(100+i*13,94,2,i%4?4:8);
    }
    ctx.fillStyle='#ffe3a9';ctx.fillRect(246,36,20,6);
    ctx.fillRect(253,29,6,20);
  });
  return map;
}
