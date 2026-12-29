import {readFileSync,writeFileSync,mkdirSync} from 'node:fs';
import {resolve,join} from 'node:path';
import {run,suite,aggregate,TARGET,VERSION} from './lab.mjs';
import {SCENES} from './model.mjs';
import {createHash} from 'node:crypto';
import {execFileSync} from 'node:child_process';

function save(folder,name,data){
  writeFileSync(join(folder,name),typeof data==='string'?data:JSON.stringify(data,null,2)+'\n',{flag:'wx'});
}
function sourceInfo(){
  let head;
  try{head=execFileSync('git',['rev-parse','HEAD'],{encoding:'utf8'}).trim()}catch{head=null}
  const files=['model','observe','contact','predict','lab','cli'].map(k=>k+'.mjs');
  const sources=Object.fromEntries(files.map(f=>[f,createHash('sha256').update(readFileSync(new URL(f,import.meta.url))).digest('hex')]));
  return {version:VERSION,node:process.version,head,sources,at:new Date().toISOString(),targetSeconds:TARGET};
}
const [command,param,dest]=process.argv.slice(2);
if(command==='batch'&&param){
  const out=resolve(param);mkdirSync(out,{recursive:true});
  save(out,'run.json',sourceInfo());
  const rows=Array.from(suite(),(c,i)=>({id:i+1,...run(c,false)}));
  const summary=aggregate(rows);
  save(out,'trials.jsonl',rows.map(r=>JSON.stringify(r)).join('\n')+'\n');
  save(out,'summary.json',summary);
  save(out,'examples.json',SCENES.map(([name,c])=>({name,...run(c,false)})));
  console.log(JSON.stringify(summary,null,2));
}else if(command==='trial'&&param&&dest){
  const out=resolve(dest);mkdirSync(out,{recursive:true});
  const data=readFileSync(param,'utf8').replace(/^\uFEFF/,'');
  const input=JSON.parse(data);
  if(input.version&&input.version!==VERSION)throw Error('Unknown version');
  const conf=input.config??input;
  if(!conf||typeof conf!=='object'||Array.isArray(conf))throw Error('Expected a scene object');
  const trial=run(conf);
  save(out,'trial.json',JSON.stringify(trial)+'\n');
  save(out,'run.json',sourceInfo());
  console.log({hit:trial.hit,results:trial.results});
}else{
  console.log('node cli.mjs batch OUT_DIR | trial CONFIG.json OUT_DIR');process.exitCode=2;
}
