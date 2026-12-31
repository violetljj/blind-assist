import {corridor} from './corridor.mjs';
export const sources=['tracks','guards','corridor'];
export const channels={
  open:corridor({mode:'open'}),inward:corridor({mode:'inward'}),repeat:corridor({mode:'repeat'}),
  either:corridor(),strong:corridor({strong:true}),circle:corridor({height:1}),
  broad:corridor({height:.8}),firm:corridor({inner:.6}),inner:corridor({inner:.72}),
  narrow:corridor({width:.85}),loose:corridor({threshold:5}),tight:corridor({threshold:5.9}),
  short:corridor({frames:2}),four:corridor({frames:4}),steady:corridor({spread:0}),
  mid:corridor({mode:'open',width:.85}),quarter:corridor({mode:'open',width:.8,height:.6})
};
