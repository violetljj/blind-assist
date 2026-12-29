// Development experiment. All outputs go under an explicit work root.
// Each command can be run on its own. Existing complete jobs are verified
// before a skip. sweep/pool resumes only an identical, incomplete plan.
import {execFileSync} from 'node:child_process';
import {existsSync} from 'node:fs';
import {fileURLToPath} from 'node:url';
import {join,resolve} from 'node:path';
import {open,versions} from '../sweep/pool.mjs';
import {isDeepStrictEqual} from 'node:util';
import {files as acquisition} from './capture.mjs';
import {files as analysis} from './scores.mjs';

export const menu={
  "all-far.arc.tile": "port core screen pressure joint lag heads status tile vision",
  "all-far.base.tile": "port core screen joint heads status",
  "all-far.mid.tile": "port core",
  "all-far.lift.tile": "port core status",
  "all-near.arc.tile": "port core pressure joint status",
  "all-near.base": "core screen",
  "all-reference.arc.tile": "port core joint heads",
  "all-reference.base": "core screen heads",
  "all-reference.head": "core",
  "all-reference.rigid": "core",
  "all-far.track.tile": "port core",
  "rod-far.fix": "core",
  "rod-far.equal": "core",
  "rod-far.fill": "core",
  "rod-far.short": "core",
  "rod-far.ten": "core",
  "rod-far.match.tile": "port core",
  "rod-far.tall.tile": "port core",
  "rod-far.audit.tile": "port core",
  "rod-far.bands.tile": "port core",
  "rod-near.lift.tile": "port core",
  "wire-far.audit.tile": "port core pressure",
  "wire-far.gold.tile": "port core",
  "wire-far.arc.tile": "port core",
  "wire-near.audit.tile": "port core",
  "wire-reference.audit.tile": "port core",
  "wire-far.flood.tile": "port core",
  "wire-reference.gold.tile": "port core",
  "wire-far.lift.tile": "port core"
};
export const plan=Object.entries(menu).map(([name,sequence])=>({
  key:'main-'+name,tags:sequence.split(' '),
  trials:({all:6144,rod:2304,wire:1728})[name.split('-')[0]]
}));
export const count=plan.reduce((n,row)=>n+row.trials,0);
if(count!==104448)throw Error('Check plan and trajectory budget');

export function jobs(){
  const result=[];
  for(const {key,tags} of plan){
    result.push([key]);
    for(const tag of tags)if(tag==='core'||tag==='port')result.push([key,tag]);
  }
  for(const {key,tags} of plan)for(const tag of tags)
    if(!['core','port','vision'].includes(tag))result.push([key,tag]);
  for(const {key,tags} of plan)if(tags.includes('vision'))result.push([key,'vision']);
  return result;
}

if(import.meta.main){
  const [base,n='8',choice='all']=process.argv.slice(2);
  if(!base||!['all','capture','score'].includes(choice))throw Error('Expected <work-root> [threads] [all|capture|score]');
  const root=resolve(base);
  for(const args of jobs()){
    const [key,tag]=args;
    if(choice==='capture'&&tag||choice==='score'&&!tag)continue;
    const here=join(root,tag?'scores':'records',...args);
    if(existsSync(join(here,'run.json'))){
      const {manifest}=open(here);
      const sources=versions(['pool',...tag?analysis:acquisition]);
      if(!isDeepStrictEqual(manifest.sources,sources))throw Error('Sources differ at '+here);
      console.log('Verified '+args.join(' '));continue;
    }
    const program=new URL(tag?'scores.mjs':'capture.mjs',import.meta.url);
    execFileSync(process.execPath,[fileURLToPath(program),root,...args,n],{stdio:['ignore','ignore','inherit']});
    const {run,manifest}=open(here);
    console.log(args.join(' '),manifest.meta.trials,Math.round(run.wallMs)+'ms',run.digest.slice(0,12));
  }
}
