import {suite, run, TARGET} from './lab.mjs';
import {knots} from './model.mjs';

// A retrospective illustration, not a predictor. The deadline uses the referee's
// timestamp and must never be supplied to any of the three online policies.
export function forkExample(){
  const grid=Array.from(suite());
  const straight={id:328,...run(grid[327])},drift={id:330,...run(grid[329])};
  const at=drift.hit.time-TARGET,move=knots(drift.config)[1][0];
  const delivered=r=>r.frames.filter(f=>f.now<=at+1e-8);
  const frames=delivered(straight);
  if(straight.hit || move<=at || !frames.length ||
     JSON.stringify(frames)!==JSON.stringify(delivered(drift)))
    throw Error('对照场景不再共享完整观测前缀');
  return {straight,drift,at,move,count:frames.length};
}
