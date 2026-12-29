// Single-thread, read-only diagnostic on previously acquired development
// counts. Measures same-zone range support, never collision outcomes.
import {join} from 'node:path';
import {open,read} from '../sweep/pool.mjs';
import {profiles} from '../sweep/acquisition.mjs';
import {stripe} from './stripe.mjs';
import {stress} from './cnh.mjs';

const group=()=>({trials:0,frames:0,before:0,after:0,lost:0,added:0,sameCell:0,
  within6:0,beforePaths:0,afterPaths:0,beforeOnly:0,afterOnly:0});
function tally(x,a,b){
  x.frames++;
  x.before+=a.length/3;
  x.after+=b.length/3;
  for(let j=0;j<a.length;j+=3){
    for(let k=0;k<b.length;k+=3)if(a[j]===b[k]){
      x.sameCell++;
      x.within6+=+(Math.abs(a[j+1]-b[k+1])<=6);
      break;
    }
  }
}
export function compareTile(root){
  const key='pilot-all-far.tall.tile',dir=join(root,'records',key);
  const {run,manifest}=open(dir);
  const cfg={slots:profiles.field.slots,exposure:manifest.meta.opt.exposure};
  const modes=['mild','harsh'];
  const data=Object.fromEntries(modes.map(kind=>[kind,{all:group()}]));
  for(let i=0;i<run.count;i++)for(const entry of read(dir,i)){
    const seed=entry.unit.seed^0x36ac12fd;
    for(const [j,{frames}] of entry.records.entries()){
      const ref=stripe(cfg),tests=modes.map(()=>stripe(cfg));
      const family=entry.scenes[j].group;
      const keys=['all',family,'bg'+frames[0].raw.ambient.toFixed(3)];
      const rows=modes.map(kind=>keys.map(name=>data[kind][name]??=group()));
      let seen=false;
      const detected=modes.map(()=>false);
      for(const {raw} of frames){
        const a=ref(raw).local;
        if(a.length)seen=true;
        for(const [m,kind] of modes.entries()){
          const b=tests[m](stress(raw,{kind,seed})).local;
          if(b.length)detected[m]=true;
          for(const row of rows[m])tally(row,a,b);
        }
      }
      for(const [m,list] of rows.entries())for(const row of list){
        row.trials++;
        row.beforePaths+=+seen;row.afterPaths+=+detected[m];
        row.beforeOnly+=+(seen&&!detected[m]);row.afterOnly+=+(!seen&&detected[m]);
      }
    }
  }
  for(const kind of modes){
    if(data[kind].all.trials!==manifest.meta.trials)throw Error('Trial count mismatch');
    for(const row of Object.values(data[kind])){
      row.lost=row.before-row.sameCell;
      row.added=row.after-row.sameCell;
      if(row.afterPaths-row.beforePaths!==row.afterOnly-row.beforeOnly||
        row.within6>row.sameCell||row.lost<0||row.added<0)
        throw Error('Support count mismatch');
    }
  }
  return {key,digest:run.digest,cfg:{exposure:cfg.exposure},data};
}
if(import.meta.main)console.log(JSON.stringify(compareTile(process.argv[2])));
