// Presentation adapter only: the recording is the source of truth. The
// predictors receive observations from bench.mjs, never the collision ledger.
import {step} from './course.mjs';
import {rig} from './sense.mjs';
import {createPipeline,compare} from './bench.mjs';
import {VERSION,validateRun,reference,logPath} from './run.mjs';

export function createPlayer(config,boxes,path=reference(config,true)){
  const run=validateRun({version:VERSION,cfg:config,objects:boxes,poses:path});
  const {cfg,objects,poses}=run;
  const history=[],events=[],cache=[];
  let index=0,receive,ledger,latest,comparison;

  // Sensor frames are stored once per delivery (15 Hz). All intervening
  // 60 Hz snapshots point to that same frame. Scrubbing costs O(1).
  function push(pose){
    const {frame,feedback}=receive(pose);
    if(frame)latest=frame;
    const contacts=ledger.add(pose);
    events.push(...contacts);
    const hit=contacts[0]??null;
    const {left,right,part,confidence}=feedback;
    history.push({t:pose.t,left,right,part,confidence,valid:!!latest?.points.length,hit});
    cache.push({index:cache.length,pose,frame:latest,feedback,contacts,hit,rig:rig(cfg,pose)});
    comparison=null;
  }

  function rebuild(){
    cache.length=history.length=events.length=0;
    receive=createPipeline(cfg,objects);
    ledger=logPath(cfg,objects);
    latest=null;
    for(const pose of poses)push(pose);
  }
  rebuild();

  function state(){
    return {...cache[index],run,events,history};
  }

  function seek(i){
    index=Math.max(0,Math.min(poses.length-1,Math.round(Number(i)||0)));
    return state();
  }

  function branch(){
    if(index<poses.length-1){
      // Reconstruct exposure history, outstanding sensor deliveries, memory
      // and persistent overlap once, then continue incrementally from here.
      poses.length=index+1;
      rebuild();
    }
    return state();
  }

  function advance(target=null){
    if(target===null)return seek(index+1);
    if(index<poses.length-1)branch();
    if(poses[index].s<cfg.length){
      const next=step(poses[index],target,cfg);
      poses.push(next);push(next);index++;
    }
    return state();
  }

  function report(){return comparison??=compare(cfg,objects,poses)}

  return {run,cfg,objects,poses,events,history,state,seek,branch,advance,report,
    get current(){return state()},
    get index(){return index},
    get hit(){return events[0]??null}
  };
}
