import {choose} from './opponent.mjs';
self.onmessage=({data:{state,level}})=>self.postMessage(choose(state,level));
