[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/matcha-le/nonogram-solver/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/matcha-le/nonogram-solver/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

# Nonogram solver

A deterministic nonogram (paint-by-numbers) solver in a single `main.ts`
(Node 22, no dependencies). One run answers every instance in the input
directory: it reads `<id>/puzzle.txt` and writes `<id>/solution.txt`.

## Algorithm

- **Exact line solving.** Each row/column clue is compiled to a small
  automaton (block index × run length). A forward/backward DP over the
  automaton counts completions, which yields per-cell fill/empty counts:
  a cell with a zero count on one side is forced, and a line with zero
  completions is a contradiction.
- **Propagation.** Forced cells are applied through a work queue that
  re-solves only lines touched by a change, to a fixed point. Changes go
  on a trail so speculative work can be undone exactly.
- **Probing.** Unknown cells (most constrained first) are tried filled
  and empty with propagation. A contradiction fixes the opposite value;
  cells forced identically in both branches are fixed as well.
- **Search.** Depth-first search with propagation at every node branches
  on the line with the fewest completions and its most balanced cell,
  trying the value with the higher DP marginal count first.
- **Budgets by work, not by clock.** Probe and node budgets scale with
  puzzle size and every tie-break is fixed, so repeated runs produce
  byte-identical output. If a budget ever runs out, remaining unknowns
  are filled by marginal majority so every instance still gets a
  well-formed grid.

## Run locally

```sh
mkdir -p out
MAKEFUN_INPUT_DIR=path/to/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

Input/output directories default to `/input` and `/output`.
