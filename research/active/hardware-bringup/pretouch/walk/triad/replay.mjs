// Replay one archived optical trajectory, including every policy that shared it.
//   node replay.mjs GRID ID RHO AMBIENT SEED MOUNT RES MODE PITCH SPLIT [KIND] [--trace]
import {join} from 'node:path';
import {readFileSync} from 'node:fs';
import {deepStrictEqual} from 'node:assert';
import {exposures} from './design.mjs';
import {evaluate,path} from './experiment.mjs';

const args=process.argv.slice(2).filter(k=>k!=='--trace');
if(args.length<10||args.length>11)throw Error(
  'Expected GRID ID RHO AMBIENT SEED MOUNT RES MODE PITCH SPLIT [main|ideal|dense] [--trace]');
const [dir,id,rho,ambient,seed,mount,res,mode,pitch,split,kind='main']=args;
const {units}=JSON.parse(readFileSync(join(dir,'manifest.json')));
const i=units.findIndex(u=>u.id===+id&&u.kind===kind&&u.rho===+rho&&u.ambient===+ambient&&u.seed===+seed);
if(i<0)throw Error('Unknown condition');
const unit=units[i];
const matches=c=>c.mount===mount&&c.res===+res&&c.mode===mode&&c.pitch===+pitch&&c.split===+split;
const config=[...exposures(unit)].find(matches);
if(!config)throw Error('Unknown optical configuration for '+kind);
const expected=readFileSync(join(dir,String(i).padStart(4,'0')+'.jsonl'),'utf8')
  .trim().split('\n').map(line=>JSON.parse(line)).filter(matches);
const trace=[];
function step(model,pose,frame,v){
  trace.push({t:pose.t,model,s:pose.s,frame:frame?.t??null,
    n:frame?.points.length??null,accepted:v.update?.length??null,
    pressure:Math.max(v.left,v.right),source:v.source,captured:v.captured,part:v.part});
}
const rows=evaluate(unit,config,process.argv.includes('--trace')?step:null);
deepStrictEqual(JSON.parse(JSON.stringify(rows)),expected);
console.log(JSON.stringify({verified:true,block:i,hit:path(unit.id).hit,rows,...(trace.length?{trace}:{})}));
