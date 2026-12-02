# nonogram-solver-01-run-20261202
[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/xantuyz/nonogram-solver-01-run-20261202/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/xantuyz/nonogram-solver-01-run-20261202/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

A nonogram solver written from scratch in TypeScript (Node 22, erasable
syntax, no dependencies). It reads every `puzzle.txt` under
`$MAKEFUN_INPUT_DIR` (default `/input`) and writes
`$MAKEFUN_OUTPUT_DIR/<id>/solution.txt` for each instance.

## How it works

1. **Exact line solving.** Each row/column is solved exactly with a
   forward/backward dynamic program over its clue: a cell is written only
   when every placement consistent with the clue agrees on it. Propagation
   runs to a fixed point with dirty-line tracking, so only lines that
   changed are re-solved.
2. **Probing.** On small and medium puzzles, every unknown cell is tried
   both ways at the root; a value that contradicts is ruled out, and cells
   both trials agree on are kept.
3. **Depth-first search.** Branches on the median unknown cell of the line
   with the fewest unknowns; the value tried first follows the cell's fill
   marginal, computed by a counting DP over that line's placements. The
   search is iterative (explicit stack) and every budget is counted in
   units of work (line solves, nodes, iterations) — never in wall-clock
   time — so two runs write byte-identical output.
4. **Simulated annealing (lottery ticket).** For puzzles the exact search
   cannot finish (hard medium draws and the 60–70 grids), a deterministic
   annealer keeps every row clue-exact and minimises the columns' Hamming
   distance to feasibility, with block moves (shift a whole block, or jump
   it to another valid start) and a fixed iteration budget from a PRNG
   seeded by the puzzle text. It only scores if it reaches cost 0.

## Measured results (practice set, `grade-local --driver process`)

- **Score 600,000** — instances i001–i006 solved (1,000,000 each), i007–i010
  not solved (0 each). Baseline line-guess 1.0.0 scores 200,000 on the
  same set.
- Wall time ≈ 7 s for the whole set (limit 60 s).
- Deterministic: two runs produce byte-identical `/output`.
- Three synthetic sets drawn from the kit generator: scores 600,000 /
  500,000 / 600,000 (min / median / max), max time ≈ 13 s. One synthetic
  medium puzzle (47×49) is an outlier-hard draw: even the kit's own
  reference search fails on it within a 2,000,000 work budget.

## Limits

The 60–70 random grids are the hard part: line solving leaves ~4,000 of
~4,020 cells unknown and the annealer plateaus at a column cost of roughly
200–600, far from 0. A solver that cracks those needs a stronger idea
(belief-propagation-guided decimation is the most promising direction, not
attempted here).

## License

MIT — see `LICENSE`.
