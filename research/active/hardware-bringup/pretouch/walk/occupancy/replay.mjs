// Pick a block, not a new trial. Assert all archived decisions before printing.
import {join} from 'node:path';
import {readFileSync} from 'node:fs';
import {deepStrictEqual} from 'node:assert';
import {evaluate} from './design.mjs';

const [root,stage,index,mode]=process.argv.slice(2);
if(!['dev','check'].includes(stage)||!/^\d+$/.test(index))
  throw Error('node replay.mjs ROOT dev|check BLOCK [--trace]');
const read=path=>JSON.parse(readFileSync(join(root,path)));
const unit=read(stage+'/manifest.json').units[Number(index)];
if(!unit)throw Error('Unknown block');
const chosen=stage==='dev'?null:read('selection.json').control;
const expected=readFileSync(join(root,stage,String(+index).padStart(4,'0')+'.jsonl'),'utf8')
  .trim().split('\n').map(s=>JSON.parse(s));
const trace=[];
const rows=evaluate(unit,chosen,mode==='--trace'?(name,v)=>trace.push({name,...v}):null);
deepStrictEqual(JSON.parse(JSON.stringify(rows)),expected);
console.log(JSON.stringify({verified:true,unit,rows,...(trace.length?{trace}:{})}));
