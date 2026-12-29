// Fixed contrasts: methods within a view, the same method under different
// inputs, or matched scene prefixes across two physical recordings.
import {primary,deployViews} from './choices.mjs';
import {cross} from './cross.mjs';

const method=(base,next)=>({base,next,before:primary});
const view=(base,i)=>({base,before:primary,after:deployViews[i]});
const acquisition=(stage,tag='deploy')=>({stage,tag});
const field=acquisition('field'),head=acquisition('head');
const common=['R','liveD','liveQ','regionalQ'].map(m=>method('p1',m));
const shoulderSet=stage=>{
  const source=acquisition(stage,'arm');
  return [source,source,[
    method('p1','armD'),method('liveD','armD'),method('R','armR'),
    method('regionalQ','armQ'),method('p1','armR'),method('p1','armQ')]];
};
const fixture=acquisition('field','fixture');
const adjusted=mode=>primary.replace('body/',mode+'/');
const yawTests=['liveD','R'].flatMap(base=>
  ['bodyPanel','bodyCrooked','bodyGuard','bodySkew'].flatMap(prefix=>
    ['body',prefix+'0',prefix+'100'].map(source=>({
      base,before:adjusted(source),after:adjusted(prefix+'50')}))));
export const sets={
  fixture:[fixture,fixture,yawTests],
  arm:shoulderSet('field'),glanceAtArm:shoulderSet('shoulder'),
  chest:[field,field,[...common,method('R','liveD'),method('liveD','regionalQ'),
    method('liveQ','regionalQ')]],
  inputs:[field,field,[...[1,2,3,4,5,6,7,8,9,10].map(i=>view('liveD',i)),
    view('regionalQ',11),view('regionalQ',8)]],
  forehead:[head,head,[...common,method('p1','regionalD'),method('liveD','regionalD'),
    method('liveQ','regionalQ')]],
  mounts:[field,head,[method('p1','p1'),method('liveD','liveD'),method('liveQ','liveQ'),
    method('liveD','regionalD'),method('regionalQ','regionalQ')]],
  layers:[acquisition('field','layers'),acquisition('field','layers'),[
    ...['one','all','none'].map(m=>method(m,'lanes')),
    ...['oneLayer','allLink','noLink'].map(m=>method(m,'liveD'))]],
  optics:[acquisition('stress','contest'),acquisition('field','contest'),
    ['p1','lanes','R','D','Q'].map(base=>({base}))],
  fast:[acquisition('field','dispatch'),acquisition('field','retime'),
    [0,4,8].flatMap(lag=>['A','P'].map(g=>method('D'+g+lag,'D-fifo-'+lag)))
      .map(c=>c.next.endsWith('-0')?{...c,next:'D-auto-0'}:c)
      .concat(method('p1','D-auto-off'))]
};

if(import.meta.main){
  const [root,key]=process.argv.slice(2);
  if(!Object.hasOwn(sets,key))throw Error('Expected one of: '+Object.keys(sets).join(', '));
  console.log(JSON.stringify(cross(root,...sets[key],{bootstrap:!process.argv.includes('--counts')})));
}
