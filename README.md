# Nonogram solver

[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/khyrevenge399-web/nonogram-solver/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

A fast, deterministic nonogram solver in a single file (`main.ts`, Node 22,
standard library only), written from scratch for the make.fun
nonogram-solver-01 bounty.

## How it works

- **Exact line solving.** Each row and column is solved by forward/backward
  dynamic programming over block placements (with prefix sums), deriving
  every cell all consistent placements agree on. Lines are re-solved to a
  fixed point with dirty-line tracking, so each propagation step only
  re-solves lines that changed.
- **Full probing.** At each search node (once the grid is constrained
  enough for probing to pay off), every unknown cell is tried both ways
  with propagation: a value that contradicts is ruled out, and cells both
  trials agree on are kept.
- **Backtracking search.** When propagation and probing stall, the solver
  branches on the most constrained line: whole-line placements when there
  are few of them, otherwise the single cell whose fill marginal (from
  placement counting) is closest to one half, likelier value first.
- **Work budgets, never the clock.** Every puzzle gets a fixed budget of
  line solves (proportional to its size, with a floor and a cap), so two
  runs on the same input produce byte-identical output. If a puzzle is
  not solved within its budget, a best-effort complete grid is still
  written for it, so every instance is always answered in format.

## Practice result

600,000 / 1,000,000 on the kit's practice set (i001–i006 solved;
the four 60–70 puzzles exceed the work budget), versus 200,000 for the
house baseline line-guess 1.0.0. Full run takes ~15 s locally, inside
the 60 s wall budget.

## Run

```sh
MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

Reads `/input/<id>/puzzle.txt` (or `$MAKEFUN_INPUT_DIR`) and writes
`/output/<id>/solution.txt` (or `$MAKEFUN_OUTPUT_DIR`) for i001–i010.
