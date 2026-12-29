import {readFileSync} from 'node:fs';
import {compare} from './bench.mjs';
import {validateRun} from './run.mjs';

// Accept the same export as the browser; never trust embedded outcomes or traces.
try{
  const [input,...extra]=process.argv.slice(2);
  if(!input||extra.length)throw Error('用法：node bench-cli.mjs 文件.json（或用 - 从标准输入读取）');
  const data=JSON.parse(readFileSync(input==='-'?0:input,'utf8').replace(/^\uFEFF/,''));
  const {cfg,objects,poses}=validateRun(data);
  console.log(JSON.stringify(compare(cfg,objects,poses),null,2));
}catch(err){
  console.error(err.message);
  process.exitCode=1;
}
