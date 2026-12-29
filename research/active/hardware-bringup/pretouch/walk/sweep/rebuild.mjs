// Clean-room recipe for the fixed experiments. The smaller "main" path
// runs just the two fits and the paired chest comparison, not the search.
import {execFileSync} from 'node:child_process';
import {fileURLToPath} from 'node:url';
import {existsSync,readFileSync,readdirSync,writeFileSync} from 'node:fs';
import {resolve,join} from 'node:path';
import {availableParallelism} from 'node:os';
import {hash,json} from './pool.mjs';
import {expected} from './choices.mjs';

export function steps(path='main',jobs=6){
  if(!['models','main','study'].includes(path))throw Error('Expected models, main or study');
  if(!Number.isInteger(jobs)||jobs<1||jobs>Math.min(12,availableParallelism()))throw Error('Invalid jobs');
  const tasks=[];
  const command=(file,...args)=>tasks.push({file,args});
  const write=(output,file,...args)=>tasks.push({output,file,args});
  const full=path==='study';
  command('record','fit',jobs);
  command('extract',jobs,'balance','--edge','--balance');
  command('learn','depth','db','balance');
  command('learn','quality','qb','balance');
  const stage=(name,tags,delay)=>{
    command('record',name,jobs);
    for(const tag of tags.split(' ')){
      command('run',name,tag,jobs);
      command('summarize',name,tag);
      if(tag==='contest')write('results/'+name+'/'+tag+'/changes.json','paired',name,tag);
    }
    if(delay)write('records/'+name+'/visibility'+(delay===33?'33':'')+'.json',
      'visibility',name,...(delay===33?[33]:[]));
  };
  if(path!=='models'){
    stage('field',full?'deploy layers contest travel dispatch retime arm repeat hints fixture':'deploy',33);
    write('results/contrast-chest.json','report','chest');
    write('results/field/anatomy.json','anatomy','field');
    write('results/field/invisible.json','invisible','field');
    write('results/field/feed-check.json','feed-check','field');
  }
  if(full){
    stage('exam','contest echoes wear limited dispatch retime',100);
    stage('stress','contest dispatch retime',100);
    stage('head','deploy travel hints',33);
    stage('shoulder','arm repeat');
    write('results/field/feed-fixture.json','feed-check','field','fixture');
    for(const key of ['inputs','forehead','mounts','optics','layers','fast','arm','glanceAtArm','fixture'])
      write('results/contrast-'+key+'.json','report',key);
    for(const tag of ['anatomy','invisible','feed-check'])write('results/head/'+tag+'.json',tag,'head');
    for(const stage of ['field','head'])
      write('results/'+stage+'/hints/changes.json','paired',stage,'hints');
    for(const stage of ['field','shoulder'])
      write('results/'+stage+'/pulse-study-bounds.json','pulse-study',stage);
  }
  write('audit-'+path+'.json','verify');
  return tasks;
}

function fitted(root,name){
  const dir=join(root,'models'),file=join(dir,name+'.json');
  if(!existsSync(file))return false;
  const meta=json(join(dir,name+'.meta.json'));
  if(meta.sha256!==expected[name]||hash(readFileSync(file))!==expected[name]||
    meta.source!==json(join(root,'balance','run.json')).digest)throw Error('Changed model '+name);
  return true;
}

export function rebuild(root,tasks,resume=false){
  if(!resume&&existsSync(root)&&readdirSync(root).length)throw Error('Expected an empty output directory');
  for(const {file,args,output} of tasks){
    const script=fileURLToPath(new URL('./'+file+'.mjs',import.meta.url));
    const child=[script,root,...args.map(String)];
    console.error(file,...args);
    if(resume){
      if(file==='learn'&&fitted(root,args[1]))continue;
      if(['record','extract','run'].includes(file))child.push('--resume');
      if(file==='summarize'&&existsSync(join(root,'results',...args,'summary.json')))continue;
    }
    if(output){
      const path=join(root,output);
      const data=execFileSync(process.execPath,child,{encoding:'utf8',maxBuffer:16*1024*1024});
      const value=JSON.parse(data);
      if(existsSync(path)){
        if(!resume||JSON.stringify(json(path))!==JSON.stringify(value))
          throw Error('Changed report '+path);
      }else writeFileSync(path,data,{flag:'wx'});
    }else{
      execFileSync(process.execPath,child,{stdio:'inherit'});
      if(file==='learn'&&!fitted(root,args[1]))throw Error('Missing fit');
    }
  }
}

if(import.meta.main){
  const [root,name='main',jobs='6',...flags]=process.argv.slice(2);
  if(!root||flags.some(x=>!['--resume','--plan'].includes(x)))throw Error('Invalid options');
  const tasks=steps(name,Number(jobs));
  if(flags.includes('--plan'))console.log(JSON.stringify(tasks,null,1));
  else rebuild(resolve(root),tasks,flags.includes('--resume'));
}
