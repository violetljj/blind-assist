// Offline bundle. Keep npm payloads and outputs outside the source tree.
import {readFileSync,writeFileSync,mkdirSync} from 'node:fs';
import {resolve,dirname,join} from 'node:path';
import {fileURLToPath} from 'node:url';
import {createRequire} from 'node:module';
const walk=process.argv.includes('--walk');
const source=join(dirname(fileURLToPath(import.meta.url)),walk?'walk':'.');
const entry=walk?'walk.mjs':'ui.mjs',style=walk?'walk.css':'style.css';
const work=resolve(process.argv[2]||'artifacts.local/work/pretouch-build');
const deps=join(work,'deps','node_modules');
const req=createRequire(import.meta.url);
const esbuild=req(join(deps,'esbuild'));
const three=req(join(deps,'three/package.json'));
if(esbuild.version!=='0.25.11'||three.version!=='0.180.0')throw Error('Use the pinned packages in README.md');
const result=await esbuild.build({entryPoints:[join(source,entry)],nodePaths:[deps],
  platform:'browser',format:'iife',bundle:true,target:'es2022',minify:true,legalComments:'inline',write:false});
const css=readFileSync(join(source,style),'utf8')+(walk?'\n'+readFileSync(join(source,'photons.css'),'utf8'):'');
const license=readFileSync(join(deps,'three/LICENSE'),'utf8');
const html=readFileSync(join(source,'index.html'),'utf8')
  .replace('<link rel="stylesheet" href="./'+style+'">',()=>'<style>'+css+'</style>')
  .replace('<script type="module" src="./'+entry+'"></script>',()=>
    '<!-- Bundled three.js and OrbitControls\n'+license+'-->\n<script>'+result.outputFiles[0].text+'</script>');
mkdirSync(work,{recursive:true});
const file=join(work,walk?'Walk.html':'PreTouch.html');
writeFileSync(file,html);
console.log(file);
