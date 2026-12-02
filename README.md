[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/matcha-le/nonogram-solver/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/matcha-le/nonogram-solver/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

# Nonogram solver

Deterministic nonogram solver for the make.fun
`nonogram-solver-01-run-20261202` competition. Reads ten puzzle
instances, writes a solution grid for each.

## Algorithm

A portfolio run in fixed order under a shared work budget (counted in
work units, never by clock, so runs are byte-identical):

1. **Exact line solving.** Each clue compiles to an O(n·k) placement DP
   over ready states; forward/backward reachability yields forced
   cells and contradictions. A queue propagates touched lines only.
2. **Belief propagation.** Weighted line DPs give per-line fill
   marginals; damped BP produces a log-odds belief per cell. Confident
   cells are fixed in descending-confidence stages.
3. **Probing + DFS.** Singleton-consistency probing to a fixpoint, then
   DFS with propagation, conflict-directed backjumping, and a
   placement-DFS endgame.
4. **Decimation.** BP-guided decimation fixes confident batches
   verified by probing; checkpoints seed probing-DFS restarts with
   seeded message jitter.
5. **Boundary repair.** Two decimation attempts define a confident
   boundary (agreed fixes); placement/probing DFS solves the residual
   region, growing it by refined conflict cores when the boundary
   proves infeasible.

Solved grids are validated against all clues; a well-formed grid is
always written for every instance.

## Run locally

```sh
node main.ts
```

Reads `/input/<id>/puzzle.txt`, writes `/output/<id>/solution.txt`
(overridable via `MAKEFUN_INPUT_DIR` / `MAKEFUN_OUTPUT_DIR`). Node 22,
no dependencies.
