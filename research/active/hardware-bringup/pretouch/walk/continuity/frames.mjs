// Only the extra path changes. Include an explicit no-speed-bank control.
import {tracks} from './tracks.mjs';
import {pooling} from './pooling.mjs';

export const sources=['tracks','pooling'];
export const channels={};
for(const frames of [1,2,3,4]){
  channels['p'+frames]={make:p=>pooling(p,{frames})};
  channels['t'+frames]={make:p=>tracks(p,{frames})};
}
channels.steady={make:p=>tracks(p,{frames:4,spread:0})};
