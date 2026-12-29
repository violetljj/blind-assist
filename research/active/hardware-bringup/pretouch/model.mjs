// Centimetres, seconds. A right-handed frame: +X wearer's right, +Y up, walk toward -Z.
export const BASE = Object.freeze({
  height: 176, shift: 8, motion: 'fixed', speed: 120,
  edge: 14, level: 163, thick: 8, depth: 8,
  pitch: 0, sensor: 'fine', delay: 100, hold: 600, seed: 17
});
export const LIMITS = {
  height: [150, 195], shift: [-12, 12], speed: [50, 180], edge: [-65, 45],
  level: [95, 205], thick: [1, 24], depth: [3, 120], pitch: [-20, 20],
  delay: [0, 600], hold: [0, 1800], seed: [0, 2147483647]
};
export const MODELS = ['A', 'B', 'C'];
export const NAMES = { A: '固定宽框', B: '静态轮廓', C: '头位观测' };
export const PARTS = { head:'头部', neck:'颈部', chest:'躯干', left:'左肩', right:'右肩', box:'上半身' };
export const RATE = 15;
export const START = 310;
export const SENSORS = {
  fine: {cols:96, rows:64, drop:0, noise:0, poseError:0},
  rough: {cols:32, rows:24, drop:0.25, noise:2, poseError:3},
  sparse: {cols:8, rows:8, drop:0, noise:0, poseError:0}
};
export const SCENES = [
  ['偏头碰杆', {}],
  ['居中擦过', {shift:0}],
  ['右肩突出物', {level:137, edge:19, shift:0, thick:12}],
  ['高过头顶', {level:188, edge:-50, shift:0}],
  ['细杆漏测', {level:163, edge:-32, sensor:'sparse', thick:2, shift:0}],
  ['临近才偏头', {motion:'late', shift:10, edge:14}],
  ['退回深檐下', {edge:6, depth:94, shift:-10, motion:'return', level:166, thick:12}],
  ['横杆出视野', {edge:-40, level:169, shift:0, hold:0}]
];

export function config(overrides = {}) {
  for (const k of Object.keys(overrides)) if (!Object.hasOwn(BASE,k)) throw Error('未知参数 '+k);
  const c = {...BASE, ...overrides};
  for (const [key,[lo,hi]] of Object.entries(LIMITS))
    if (!Number.isInteger(c[key]) || c[key]<lo || c[key]>hi) throw RangeError('参数越界 '+key);
  if (!['fixed','late','return'].includes(c.motion) || !Object.hasOwn(SENSORS,c.sensor))
    throw Error('无效传感器或动作');
  return c;
}

// Nominal dimensions are shared calibration data. Pose is supplied separately.
export function body(height, offset) {
  return [
    {id:'head',  p:[offset,height-13.5,0], r:[10,13.5,11]},
    {id:'neck',  p:[offset/2,height-29,0], r:[7,10,7]},
    {id:'left',  p:[-15,height-39,0], r:[11,10,11]},
    {id:'right', p:[15,height-39,0], r:[11,10,11]},
    {id:'chest', p:[0,height-56,0], r:[19,24,13]}
  ];
}
export const LENS_Z = -16;
export const lensY = height => height-41;
export const railZ = (c,t) => START-c.speed*t;
export const endTime = c => (START+c.depth+55)/c.speed;
export const block = c => ({lo:[c.edge,c.level-c.thick/2,-c.depth],hi:[125,c.level+c.thick/2,0]});

// Piecewise-linear translation of the slider; no rotation or gaze inference.
export function knots(c) {
  const at = z => (START-z)/c.speed;
  if (c.motion==='late') return [[0,0],[at(90),0],[at(15),c.shift],[endTime(c),c.shift]];
  if (c.motion==='return') return [[0,c.shift],[at(-5),c.shift],[at(-45),0],[endTime(c),0]];
  return [[0,c.shift],[endTime(c),c.shift]];
}
export function headAt(c,t) {
  const pts=knots(c);
  for(let i=1;i<pts.length;i++) {
    const [a,x]=pts[i-1], [b,y]=pts[i];
    if(t<=b) return x+(y-x)*Math.max(0,(t-a)/(b-a));
  }
  return pts.at(-1)[1];
}
