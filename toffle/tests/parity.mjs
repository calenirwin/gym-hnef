// Run from the repository root. The Python engine is the reference.
import {spawnSync} from 'node:child_process';
import assert from 'node:assert/strict';
import {start,moves,play} from '../public/rules.mjs';
import {baseline} from '../public/opponent.mjs';
const python=String.raw`
from hnef.engine import *
from hnef.policies import evaluate
import json, random
rng=random.Random(41)
def sq(cell): return 11*cell[0]+cell[1]
games=[]
for seed in range(8):
    s=initial_state(Ruleset.COPENHAGEN_V2)
    game=[]
    for t in range(110):
        ms=legal_moves(s)
        choices=[[sq(m.source),sq(m.destination)] for m in ms]
        move=rng.choice(ms)
        s=apply_move(s,move)
        game.append((choices,[sq(move.source),sq(move.destination)],''.join(s.board),
                     evaluate(s,Player.DEFENDERS),s.outcome.reason if s.outcome else None))
        if s.outcome: break
    games.append(game)
print(json.dumps(games))
`;
const ref=spawnSync('python3',['-c',python],{env:{...process.env,PYTHONPATH:'src'},maxBuffer:32e6,encoding:'utf8'});
if(ref.status!==0) throw Error(ref.stderr);
let n=0;
for(const game of JSON.parse(ref.stdout)){
  let s=start();
  for(const [actions,move,board,value,reason] of game){
    assert.deepEqual(moves(s),actions);
    s=play(s,...move);
    assert.equal(s.board.join(''),board);
    assert.equal(s.reason,reason);
    assert.ok(Math.abs(baseline(s)-value)<1e-10);
    n++;
  }
}
console.log('Matched Python legal sets, transitions, outcomes and heuristic-v1 on',n,'plies');
