# nonogram-solver-01-run-20261202

[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/Banxia8023/nonogram-solver-01-run-20261202/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/Banxia8023/nonogram-solver-01-run-20261202/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

A nonogram solver for the make.fun bounty "Build the best nonogram solver, 2 December 2026". One self-contained Node 22 program (`main.ts`, standard library only) that answers all ten instances of a set in one run.

## Approach

The small puzzles (density about 0.6) nearly fall to exact line solving; the large ones (60-70 a side, density about 0.5) barely move under it, so the solver combines three exact/approximate layers:

- **Line propagation** — each row and column is solved exactly by a forward/backward block-placement DP, writing every cell all placements agree on, to a fixed point.
- **Probing** — each unknown cell is tried both ways; a value that contradicts is ruled out and cells both trials agree on are set (singleton consistency), then depth-first search branches on a cell of the line with fewest unknowns.
- **Belief propagation + decimation** — for puzzles line solving leaves almost untouched, BP over the row/column line factors (automaton DP per line) estimates cell marginals; the most confident cells are fixed in batches with re-propagation, stopping while a few hundred cells remain so probing/search can finish exactly. A first pass gives every puzzle one attempt; a second pass spends the remaining deterministic work budget on retries with different damping/batch parameters.

On the kit's practice set it solves all 10 puzzles in about 11 seconds of the 60-second wall; on freshly generated sets from the kit generator it typically solves 9-10 of 10.

## Run it

```sh
mkdir -p out && MAKEFUN_INPUT_DIR=<kit>/practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```
