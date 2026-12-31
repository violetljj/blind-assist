import {makeTrack} from './lateral.mjs';

export const sources=['tracks','lateral','guards'];
export const channels={
  base:makeTrack({width:.72,height:.72}),
  x:makeTrack({width:1,height:.65}),
  y:makeTrack(),both:makeTrack({width:.85,height:.85}),
  flat:makeTrack({width:.65,height:.8,shape:'box'}),
  tall:makeTrack({width:.6,height:1}),
  equal:makeTrack({width:.65,height:.65}),
  loose:makeTrack({width:.75,height:1}),
  firm:makeTrack({width:.6,height:.85}),
  far:makeTrack({width:.65,height:.95,threshold:5}),
  first:makeTrack({frames:1}),second:makeTrack({frames:2}),
  steady:makeTrack({spread:0}),stricter:makeTrack({threshold:5.9}),
  neighbour:makeTrack({width:1,height:1,padding:16}),
  sparse:makeTrack({surface:'sparse'}),unfiltered:makeTrack({surface:'all'})
};
