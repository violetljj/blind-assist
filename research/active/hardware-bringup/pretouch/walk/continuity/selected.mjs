// Frozen before scoring the new synthetic draws.
import {corridor} from './corridor.mjs';
import {tracks} from './tracks.mjs';
import {pooling} from './pooling.mjs';
import {clear} from './guards.mjs';

export const sources=['corridor','guards','tracks','pooling'];
export const selected=(options={})=>corridor({strong:true,...options});
export const channels={
  // one and two still allow the prior-point check near a tip. now omits
  // even that check; inward requires simultaneous support only at the side.
  now:selected({frames:1,mode:'inward'}),
  one:selected({frames:1}),two:selected({frames:2}),three:selected(),four:selected({frames:4}),
  inward:selected({mode:'inward'}),open:selected({mode:'open'}),
  steady:selected({spread:0}),core:{make:p=>tracks(p,{frames:3}),filter:clear},
  pooled:{make:p=>pooling(p,{frames:3}),filter:clear}
};
