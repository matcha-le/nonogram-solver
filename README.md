[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/matcha-le/nonogram-solver/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/matcha-le/nonogram-solver/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

# Nonogram solver

A deterministic nonogram solver written for the make.fun
`nonogram-solver-01-run-20261202` competition. It reads the ten puzzle
instances from the input directory and writes a solution grid for each.

## Algorithm

The solver is a portfolio of exact and belief-guided methods, run in a
fixed order under a shared work budget (budgeted by node/probe counts,
never by clock, so runs are byte-identical):

1. **Exact line solving.** Each row/column clue is compiled to a
   placement DP over ready states (O(n·k)); forward/backward
   reachability yields the cells forced filled/empty over all
   placements consistent with the current grid, plus contradiction
   detection. A queue propagates only lines touched by changes.
2. **Belief propagation.** Weighted line DPs compute per-line fill
   marginals; damped BP over the row/column factor graph produces a
   belief (log-odds) per cell. Confident cells are fixed in descending
   confidence stages, with per-cell contradiction flips.
3. **Probing and DFS.** Singleton-consistency probing (try a cell both
   ways with propagation; contradiction fixes the opposite, agreement
   fixes shared cells) runs to a fixpoint, then depth-first search with
   propagation at every node, conflict-directed backjumping, and a
   placement-DFS endgame when few unknowns remain.
4. **Probing-verified decimation.** BP-guided decimation fixes batches
   of the most confident cells, verifying candidates by probing;
   checkpoints along the decimation path seed probing-DFS restarts
   (with seeded BP-message jitter between attempts) when the final
   state proves inconsistent.

Every solved grid is validated against all clues before writing, and a
well-formed grid is always written for every instance.

## Run locally

```sh
node main.ts
```

Reads `/input/<id>/puzzle.txt`, writes `/output/<id>/solution.txt`
(overridable via `MAKEFUN_INPUT_DIR` / `MAKEFUN_OUTPUT_DIR`). Requires
Node 22; no dependencies.
