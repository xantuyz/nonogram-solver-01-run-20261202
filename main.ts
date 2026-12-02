// Nonogram solver — written from scratch for make.fun nonogram-solver-01-run-20261202.
//
// Approach (own implementation of standard algorithmic ideas: exact line solving
// by forward/backward DP, probing, depth-first search with dirty-line incremental
// propagation, and a simulated-annealing fallback for the big random grids):
//   1. Parse puzzle.txt (width/height, row clues, column clues).
//   2. Propagate the exact line solver to a fixed point (dirty-line tracking).
//   3. Probe (small/medium puzzles only) at the root.
//   4. Depth-first search: branch on the middle unknown cell of the line with
//      the fewest unknowns; value order follows the cell's fill marginal from a
//      counting DP over that line's placements.
//   5. For the big (60-70) puzzles, if DFS cannot finish within its work
//      budget, run a deterministic simulated-annealing local search whose rows
//      always satisfy their clues and whose cost is the columns' distance to
//      feasibility.
//   6. Always write a valid answer for every instance (partial grids score 0
//      but keep the entry well-formed).
//
// Determinism: every budget is counted in units of work (line solves, search
// nodes, annealing iterations), never in wall-clock time. All randomness comes
// from a PRNG seeded by a hash of the puzzle text. No Date.now(), no
// Math.random() in any decision. The program reads no environment variable for
// decisions (only MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR for paths, as the
// starter does).

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const U = 0; // unknown
const F = 1; // filled
const E = 2; // empty

// ---------------------------------------------------------------------------
// Small utilities
// ---------------------------------------------------------------------------

function hashString(s: string): number {
  // FNV-1a, 32-bit.
  let h = 0x811c9dc5;
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 0x01000193);
  }
  return h >>> 0;
}

// Deterministic PRNG (mulberry32).
function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// ---------------------------------------------------------------------------
// LineTool — exact solving of one line against its clue.
//
// The line lives in `line[0..len)`. `solve` writes, for every cell, the value
// forced by ALL placements consistent with the clue (U when the placements
// disagree), and answers false when no placement fits. `marginals` fills
// `prob[c]` with the fraction of placements that fill cell c.
// ---------------------------------------------------------------------------

export class LineTool {
  line: Int8Array;
  out: Int8Array;
  prefF: Int32Array;
  prefE: Int32Array;
  fwd: Uint8Array;
  bwd: Uint8Array;
  canEmpty: Uint8Array;
  diff: Int32Array;
  fwdC: Float64Array;
  bwdC: Float64Array;
  prob: Float64Array;
  maxL: number;
  maxK: number;

  constructor(maxL: number, maxK: number) {
    this.maxL = maxL;
    this.maxK = maxK;
    this.line = new Int8Array(maxL);
    this.out = new Int8Array(maxL);
    this.prefF = new Int32Array(maxL + 1);
    this.prefE = new Int32Array(maxL + 1);
    this.fwd = new Uint8Array((maxK + 1) * (maxL + 1));
    this.bwd = new Uint8Array((maxK + 1) * (maxL + 1));
    this.canEmpty = new Uint8Array(maxL);
    this.diff = new Int32Array(maxL + 1);
    this.fwdC = new Float64Array((maxK + 1) * (maxL + 1));
    this.bwdC = new Float64Array((maxK + 1) * (maxL + 1));
    this.prob = new Float64Array(maxL);
  }

  // Forward feasibility table into this.fwd; returns whether any placement fits.
  forward(len: number, clue: number[]): boolean {
    const k = clue.length;
    const line = this.line;
    const prefF = this.prefF;
    const prefE = this.prefE;
    const fwd = this.fwd;
    const W1 = len + 1;
    prefF[0] = 0;
    prefE[0] = 0;
    for (let i = 0; i < len; i++) {
      const c = line[i]!;
      prefF[i + 1] = prefF[i]! + (c === F ? 1 : 0);
      prefE[i + 1] = prefE[i]! + (c === E ? 1 : 0);
    }
    for (let i = 0; i <= len; i++) fwd[i] = prefF[i] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const blen = clue[j - 1]!;
      const base = j * W1;
      const prev = (j - 1) * W1;
      fwd[base] = 0;
      for (let i = 1; i <= len; i++) {
        let ok = 0;
        if (fwd[base + i - 1] === 1 && line[i - 1] !== F) ok = 1;
        if (ok === 0) {
          const s = i - blen;
          if (s >= 0 && prefE[i]! - prefE[s]! === 0) {
            if (j === 1) {
              if (fwd[s] === 1) ok = 1;
            } else if (s >= 1 && line[s - 1] !== F && fwd[prev + s - 1] === 1) {
              ok = 1;
            }
          }
        }
        fwd[base + i] = ok;
      }
    }
    return fwd[k * W1 + len] === 1;
  }

  // Backward feasibility table into this.bwd. Assumes forward() ran (pref arrays).
  backward(len: number, clue: number[]): void {
    const k = clue.length;
    const line = this.line;
    const prefF = this.prefF;
    const bwd = this.bwd;
    const W2 = len + 1;
    for (let i = 0; i <= len; i++) bwd[k * W2 + i] = prefF[len]! - prefF[i]! === 0 ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const blen = clue[j]!;
      const base = j * W2;
      const next = (j + 1) * W2;
      bwd[base + len] = 0;
      for (let i = len - 1; i >= 0; i--) {
        let ok = 0;
        if (line[i] !== F && bwd[base + i + 1] === 1) ok = 1;
        if (ok === 0) {
          const e = i + blen;
          if (e <= len && this.prefE[e]! - this.prefE[i]! === 0) {
            if (j === k - 1) {
              if (bwd[k * W2 + e] === 1) ok = 1;
            } else if (e < len && line[e] !== F && bwd[next + e + 1] === 1) {
              ok = 1;
            }
          }
        }
        bwd[base + i] = ok;
      }
    }
  }

  // Full exact solve of the line in this.line[0..len). Writes forced values
  // into this.out and returns false on contradiction.
  solve(len: number, clue: number[]): boolean {
    const k = clue.length;
    if (!this.forward(len, clue)) return false;
    this.backward(len, clue);
    const line = this.line;
    const out = this.out;
    const fwd = this.fwd;
    const bwd = this.bwd;
    const canEmpty = this.canEmpty;
    const diff = this.diff;
    const W1 = len + 1;
    const W2 = len + 1;
    // canEmpty[c]: some placement leaves c empty.
    for (let c = 0; c < len; c++) {
      if (line[c] === F) {
        canEmpty[c] = 0;
        continue;
      }
      let ce = 0;
      for (let j = 0; j <= k; j++) {
        if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
          ce = 1;
          break;
        }
      }
      canEmpty[c] = ce;
    }
    // canFill via difference array over valid block starts.
    for (let i = 0; i <= len; i++) diff[i] = 0;
    for (let j = 0; j < k; j++) {
      const blen = clue[j]!;
      for (let s = 0; s + blen <= len; s++) {
        if (this.prefE[s + blen]! - this.prefE[s]! !== 0) continue;
        let leftOk: boolean;
        if (j === 0) leftOk = fwd[s] === 1;
        else leftOk = s >= 1 && line[s - 1] !== F && fwd[j * W1 + s - 1] === 1;
        if (!leftOk) continue;
        const e = s + blen;
        let rightOk: boolean;
        if (j === k - 1) rightOk = bwd[k * W2 + e] === 1;
        else rightOk = e < len && line[e] !== F && bwd[(j + 1) * W2 + e + 1] === 1;
        if (!rightOk) continue;
        diff[s]!++;
        diff[e]!--;
      }
    }
    let run = 0;
    for (let c = 0; c < len; c++) {
      run += diff[c]!;
      const cf = run > 0;
      const ce = canEmpty[c] === 1;
      if (!cf && !ce) return false;
      out[c] = cf && ce ? U : cf ? F : E;
    }
    return true;
  }

  // Feasibility only (forward DP). Cheaper than solve(); used for lines that
  // just became fully known.
  feasible(len: number, clue: number[]): boolean {
    return this.forward(len, clue);
  }

  // Fill prob[c] with the fraction of placements that fill cell c.
  // Returns the total number of placements (0 when infeasible).
  marginals(len: number, clue: number[]): number {
    const k = clue.length;
    const line = this.line;
    const prefF = this.prefF;
    const prefE = this.prefE;
    const fwdC = this.fwdC;
    const bwdC = this.bwdC;
    const prob = this.prob;
    const W1 = len + 1;
    const W2 = len + 1;
    const CAP = 1e9;
    prefF[0] = 0;
    prefE[0] = 0;
    for (let i = 0; i < len; i++) {
      const c = line[i]!;
      prefF[i + 1] = prefF[i]! + (c === F ? 1 : 0);
      prefE[i + 1] = prefE[i]! + (c === E ? 1 : 0);
    }
    for (let i = 0; i <= len; i++) fwdC[i] = prefF[i] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const blen = clue[j - 1]!;
      const base = j * W1;
      const prev = (j - 1) * W1;
      fwdC[base] = 0;
      for (let i = 1; i <= len; i++) {
        let v = 0;
        if (line[i - 1] !== F) v += fwdC[base + i - 1]!;
        const s = i - blen;
        if (s >= 0 && prefE[i]! - prefE[s]! === 0) {
          if (j === 1) v += fwdC[s]!;
          else if (s >= 1 && line[s - 1] !== F) v += fwdC[prev + s - 1]!;
        }
        fwdC[base + i] = v > CAP ? CAP : v;
      }
    }
    const total = fwdC[k * W1 + len]!;
    if (total === 0) return 0;
    for (let i = 0; i <= len; i++) bwdC[k * W2 + i] = prefF[len]! - prefF[i]! === 0 ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const blen = clue[j]!;
      const base = j * W2;
      const next = (j + 1) * W2;
      bwdC[base + len] = 0;
      for (let i = len - 1; i >= 0; i--) {
        let v = 0;
        if (line[i] !== F) v += bwdC[base + i + 1]!;
        const e = i + blen;
        if (e <= len && prefE[e]! - prefE[i]! === 0) {
          if (j === k - 1) v += bwdC[k * W2 + e]!;
          else if (e < len && line[e] !== F) v += bwdC[next + e + 1]!;
        }
        bwdC[base + i] = v > CAP ? CAP : v;
      }
    }
    for (let c = 0; c < len; c++) prob[c] = 0;
    for (let j = 0; j < k; j++) {
      const blen = clue[j]!;
      for (let s = 0; s + blen <= len; s++) {
        if (prefE[s + blen]! - prefE[s]! !== 0) continue;
        let left: number;
        let leftOk = true;
        if (j === 0) left = fwdC[s]!;
        else if (s >= 1 && line[s - 1] !== F) left = fwdC[j * W1 + s - 1]!;
        else {
          left = 0;
          leftOk = false;
        }
        if (!leftOk || left === 0) continue;
        const e = s + blen;
        let right: number;
        let rightOk = true;
        if (j === k - 1) right = bwdC[k * W2 + e]!;
        else if (e < len && line[e] !== F) right = bwdC[(j + 1) * W2 + e + 1]!;
        else {
          right = 0;
          rightOk = false;
        }
        if (!rightOk || right === 0) continue;
        const w = left * right;
        for (let c = s; c < e; c++) prob[c]! += w;
      }
    }
    for (let c = 0; c < len; c++) prob[c] = prob[c]! / total;
    return total;
  }
}

// ---------------------------------------------------------------------------
// Puzzle + solver
// ---------------------------------------------------------------------------

interface Puzzle {
  id: string;
  w: number;
  h: number;
  rows: number[][];
  cols: number[][];
  text: string; // puzzle.txt, for seeding
}

type Status = 'solved' | 'stuck' | 'contradiction' | 'over';

export class Solver {
  p: Puzzle;
  tool: LineTool;
  work: number; // line solves spent on this puzzle
  nodes: number;
  outOfBudget: boolean;
  solution: Int8Array | null;

  constructor(p: Puzzle) {
    this.p = p;
    let maxK = 0;
    for (const c of p.rows) maxK = Math.max(maxK, c.length);
    for (const c of p.cols) maxK = Math.max(maxK, c.length);
    this.tool = new LineTool(Math.max(p.w, p.h) + 2, maxK + 2);
    this.work = 0;
    this.nodes = 0;
    this.outOfBudget = false;
    this.solution = null;
  }

  // Copy a grid row into the tool line buffer.
  loadRow(grid: Int8Array, y: number): void {
    const W = this.p.w;
    const line = this.tool.line;
    const base = y * W;
    for (let x = 0; x < W; x++) line[x] = grid[base + x]!;
  }

  // Copy a grid column into the tool line buffer.
  loadCol(grid: Int8Array, x: number): void {
    const W = this.p.w;
    const H = this.p.h;
    const line = this.tool.line;
    for (let y = 0; y < H; y++) line[y] = grid[y * W + x]!;
  }

  // Propagate the exact line solver to a fixed point. `budget` is a shared
  // mutable object {left} counting line solves. dirtyR/dirtyC are consumed
  // (cleared) by this call.
  propagate(
    grid: Int8Array,
    dirtyR: Uint8Array,
    dirtyC: Uint8Array,
    budget: { left: number },
  ): Status {
    const { w: W, h: H, rows, cols } = this.p;
    const tool = this.tool;
    for (;;) {
      let changed = false;
      for (let y = 0; y < H; y++) {
        if (dirtyR[y] === 0) continue;
        dirtyR[y] = 0;
        this.loadRow(grid, y);
        let unknown = 0;
        for (let x = 0; x < W; x++) if (tool.line[x] === U) unknown++;
        if (unknown === 0) {
          if (budget.left <= 0) {
            this.outOfBudget = true;
            return 'over';
          }
          budget.left--;
          this.work++;
          if (!tool.feasible(W, rows[y]!)) return 'contradiction';
          continue;
        }
        if (budget.left <= 0) {
          this.outOfBudget = true;
          return 'over';
        }
        budget.left--;
        this.work++;
        if (!tool.solve(W, rows[y]!)) return 'contradiction';
        const base = y * W;
        for (let x = 0; x < W; x++) {
          if (tool.out[x] !== tool.line[x]) {
            grid[base + x] = tool.out[x]!;
            dirtyC[x] = 1;
            changed = true;
          }
        }
      }
      for (let x = 0; x < W; x++) {
        if (dirtyC[x] === 0) continue;
        dirtyC[x] = 0;
        this.loadCol(grid, x);
        let unknown = 0;
        for (let y = 0; y < H; y++) if (tool.line[y] === U) unknown++;
        if (unknown === 0) {
          if (budget.left <= 0) {
            this.outOfBudget = true;
            return 'over';
          }
          budget.left--;
          this.work++;
          if (!tool.feasible(H, cols[x]!)) return 'contradiction';
          continue;
        }
        if (budget.left <= 0) {
          this.outOfBudget = true;
          return 'over';
        }
        budget.left--;
        this.work++;
        if (!tool.solve(H, cols[x]!)) return 'contradiction';
        for (let y = 0; y < H; y++) {
          if (tool.out[y] !== tool.line[y]) {
            grid[y * W + x] = tool.out[y]!;
            dirtyR[y] = 1;
            changed = true;
          }
        }
      }
      if (!changed) break;
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === U) return 'stuck';
    return this.verify(grid) ? 'solved' : 'contradiction';
  }

  verify(grid: Int8Array): boolean {
    const { w: W, h: H, rows, cols } = this.p;
    for (let y = 0; y < H; y++) {
      if (!this.clueEq(grid, y * W, 1, W, rows[y]!)) return false;
    }
    for (let x = 0; x < W; x++) {
      if (!this.clueEq(grid, x, W, H, cols[x]!)) return false;
    }
    return true;
  }

  clueEq(grid: Int8Array, base: number, stride: number, len: number, clue: number[]): boolean {
    let run = 0;
    let ci = 0;
    for (let i = 0; i < len; i++) {
      if (grid[base + i * stride] === F) run++;
      else if (run > 0) {
        if (ci >= clue.length || clue[ci] !== run) return false;
        ci++;
        run = 0;
      }
    }
    if (run > 0) {
      if (ci >= clue.length || clue[ci] !== run) return false;
      ci++;
    }
    return ci === clue.length;
  }

  countUnknown(grid: Int8Array): number {
    let n = 0;
    for (let i = 0; i < grid.length; i++) if (grid[i] === U) n++;
    return n;
  }

  allDirty(): { r: Uint8Array; c: Uint8Array } {
    const r = new Uint8Array(this.p.h).fill(1);
    const c = new Uint8Array(this.p.w).fill(1);
    return { r, c };
  }

  // Probing at the root: for each unknown cell, try both values with
  // propagation; rule out contradicting values, keep cells both trials agree
  // on. Only used for small/medium puzzles. Mutates grid in place.
  probe(grid: Int8Array, budget: { left: number }): Status {
    const { w: W, h: H } = this.p;
    const d = this.allDirty();
    let st = this.propagate(grid, d.r, d.c, budget);
    if (st !== 'stuck') return st;
    for (let pass = 0; pass < 10; pass++) {
      let moved = false;
      for (let cell = 0; cell < grid.length; cell++) {
        if (budget.left <= 0) {
          this.outOfBudget = true;
          return 'stuck';
        }
        if (grid[cell] !== U) continue;
        const y = (cell / W) | 0;
        const x = cell % W;
        // Trial FILLED.
        const gF = grid.slice();
        gF[cell] = F;
        const dF = { r: new Uint8Array(H), c: new Uint8Array(W) };
        dF.r[y] = 1;
        dF.c[x] = 1;
        const sF = this.propagate(gF, dF.r, dF.c, budget);
        if (sF === 'solved') {
          grid.set(gF);
          return 'solved';
        }
        if (this.outOfBudget) return 'stuck';
        // Trial EMPTY.
        const gE = grid.slice();
        gE[cell] = E;
        const dE = { r: new Uint8Array(H), c: new Uint8Array(W) };
        dE.r[y] = 1;
        dE.c[x] = 1;
        const sE = this.propagate(gE, dE.r, dE.c, budget);
        if (sE === 'solved') {
          grid.set(gE);
          return 'solved';
        }
        if (this.outOfBudget) return 'stuck';
        if (sF === 'contradiction' && sE === 'contradiction') return 'contradiction';
        if (sF === 'contradiction') {
          grid.set(gE);
          moved = true;
          continue;
        }
        if (sE === 'contradiction') {
          grid.set(gF);
          moved = true;
          continue;
        }
        // Both stuck: keep cells both trials agree on.
        const changedRows = new Uint8Array(H);
        const changedCols = new Uint8Array(W);
        let any = false;
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === U && gF[i] !== U && gF[i] === gE[i]) {
            grid[i] = gF[i]!;
            changedRows[(i / W) | 0] = 1;
            changedCols[i % W] = 1;
            any = true;
          }
        }
        if (any) {
          moved = true;
          const s = this.propagate(grid, changedRows, changedCols, budget);
          if (s !== 'stuck') return s;
          if (this.outOfBudget) return 'stuck';
        }
      }
      if (!moved) break;
    }
    return 'stuck';
  }

  // Pick the branch cell: the median unknown cell of the line (row or
  // column) with the fewest unknowns. Returns {cell, fillFirst}.
  pickBranch(grid: Int8Array): { cell: number; fillFirst: boolean } {
    const { w: W, h: H, rows, cols } = this.p;
    let bestCount = Infinity;
    let bestIsRow = true;
    let bestIndex = -1;
    // Rows.
    for (let y = 0; y < H; y++) {
      let n = 0;
      for (let x = 0; x < W; x++) if (grid[y * W + x] === U) n++;
      if (n > 0 && n < bestCount) {
        bestCount = n;
        bestIsRow = true;
        bestIndex = y;
      }
    }
    // Columns.
    for (let x = 0; x < W; x++) {
      let n = 0;
      for (let y = 0; y < H; y++) if (grid[y * W + x] === U) n++;
      if (n > 0 && n < bestCount) {
        bestCount = n;
        bestIsRow = false;
        bestIndex = x;
      }
    }
    // The median unknown cell of the chosen line (a genuinely unknown cell:
    // never the midpoint position, which may already be known).
    let bestCell = -1;
    if (bestIsRow) {
      const spots: number[] = [];
      for (let x = 0; x < W; x++) if (grid[bestIndex * W + x] === U) spots.push(x);
      const mid = spots[spots.length >> 1]!;
      bestCell = bestIndex * W + mid;
    } else {
      const spots: number[] = [];
      for (let y = 0; y < H; y++) if (grid[y * W + bestIndex] === U) spots.push(y);
      const mid = spots[spots.length >> 1]!;
      bestCell = mid * W + bestIndex;
    }
    // Value order from the fill marginal of the branch cell in its line.
    let fillFirst = true;
    if (bestIsRow) {
      this.loadRow(grid, bestIndex);
      const total = this.tool.marginals(W, rows[bestIndex]!);
      if (total > 0) {
        const c = bestCell % W;
        fillFirst = this.tool.prob[c]! >= 0.5;
      }
    } else {
      this.loadCol(grid, bestIndex);
      const total = this.tool.marginals(H, cols[bestIndex]!);
      if (total > 0) {
        const c = (bestCell / W) | 0;
        fillFirst = this.tool.prob[c]! >= 0.5;
      }
    }
    return { cell: bestCell, fillFirst };
  }

  // Depth-first search, iterative (explicit stack — recursion would
  // overflow the JS stack on the big puzzles, whose search paths can be
  // thousands of branches deep). `grid` is the working grid; dirtyR/dirtyC
  // describe what changed since the parent's fixed point. Returns true when
  // solved, with the solution written into `grid`.
  dfs(grid: Int8Array, dirtyR: Uint8Array, dirtyC: Uint8Array, budget: { left: number }): boolean {
    const { w: W, h: H } = this.p;
    interface Frame {
      g: Int8Array;
      cell: number;
      order: number[];
      next: number;
    }
    const st0 = this.propagate(grid, dirtyR, dirtyC, budget);
    if (st0 === 'solved') return true;
    if (st0 !== 'stuck') return false;
    const stack: Frame[] = [];
    const pushFrame = (g: Int8Array): void => {
      const { cell, fillFirst } = this.pickBranch(g);
      stack.push({ g, cell, order: fillFirst ? [F, E] : [E, F], next: 0 });
    };
    pushFrame(grid);
    while (stack.length > 0) {
      const frame = stack[stack.length - 1]!;
      if (frame.next >= frame.order.length) {
        stack.pop();
        continue;
      }
      const v = frame.order[frame.next++]!;
      const cell = frame.cell;
      const y = (cell / W) | 0;
      const x = cell % W;
      const g2 = frame.g.slice();
      g2[cell] = v;
      const dR = new Uint8Array(H);
      const dC = new Uint8Array(W);
      dR[y] = 1;
      dC[x] = 1;
      this.nodes++;
      const st = this.propagate(g2, dR, dC, budget);
      if (st === 'solved') {
        grid.set(g2);
        return true;
      }
      if (st !== 'stuck') {
        if (this.outOfBudget) return false;
        continue;
      }
      if (this.outOfBudget) return false;
      pushFrame(g2);
    }
    return false;
  }

  // Full solve for one puzzle: propagate -> probe (small/medium) -> DFS.
  // Returns the final grid (possibly partial) and a status string.
  solvePuzzle(budget: { left: number }): { grid: Int8Array; status: string } {
    const { w: W, h: H } = this.p;
    const grid = new Int8Array(W * H);
    const n = W * H;
    // Phase 1: propagate.
    const d0 = this.allDirty();
    let st = this.propagate(grid, d0.r, d0.c, budget);
    if (st === 'solved') return { grid, status: 'solved-propagate' };
    if (st === 'contradiction') return { grid, status: 'contradiction?!' };
    if (this.outOfBudget) return { grid, status: 'over-propagate' };
    // Phase 2: probe at the root for small/medium puzzles.
    if (n <= 2600) {
      st = this.probe(grid, budget);
      if (st === 'solved') return { grid, status: 'solved-probe' };
      if (st === 'contradiction') return { grid, status: 'contradiction?!' };
      if (this.outOfBudget) return { grid, status: 'over-probe' };
    }
    // Phase 3: DFS.
    this.nodes = 0;
    this.outOfBudget = false;
    const d1 = this.allDirty();
    const ok = this.dfs(grid, d1.r, d1.c, budget);
    if (ok) return { grid, status: 'solved-dfs' };
    if (this.outOfBudget) return { grid, status: 'over-dfs' };
    return { grid, status: 'unsolved-dfs' };
  }
}

// ---------------------------------------------------------------------------
// Simulated annealing fallback for big puzzles (rows always clue-exact).
// Cost of a column = minimum Hamming distance from its current bits to a
// pattern satisfying the column clue (DP). A move shifts one block of one
// row to another valid start; only the columns the block covers change, so
// only those columns' costs are recomputed. Two move kinds:
//   - targeted (min-conflicts): pick a violated column, recover its closest
//     valid pattern from the DP, and move a block in one differing row so
//     that cell matches the pattern;
//   - random: a random block step/jump (diversification).
// Deterministic: seeded PRNG, fixed iteration budget, no wall clock.
// ---------------------------------------------------------------------------

export class Annealer {
  p: Puzzle;
  W: number;
  H: number;
  // starts[y][j]: start column of block j in row y.
  starts: number[][];
  // grid derived from starts.
  grid: Int8Array;
  colCost: Float64Array;
  totalCost: number;
  // Scratch for the column-cost DP.
  dp: Float64Array;
  choice: Uint8Array;
  pref: Int32Array;
  targetCol: Uint8Array;
  diffRows: Int32Array;
  chg: Int32Array;
  oldC: Float64Array;
  newC: Float64Array;
  maxKCol: number;

  constructor(p: Puzzle, seed: number) {
    this.p = p;
    this.W = p.w;
    this.H = p.h;
    const rng = mulberry32(seed);
    this.starts = [];
    this.grid = new Int8Array(p.w * p.h);
    // Random valid placement per row.
    for (let y = 0; y < p.h; y++) {
      const clue = p.rows[y]!;
      const st: number[] = [];
      let pos = 0;
      for (let j = 0; j < clue.length; j++) {
        const lenJ = clue[j]!;
        const maxPos = p.w - lenJ - sumTail(clue, j + 1);
        const lo = Math.max(pos, j === 0 ? 0 : st[j - 1]! + clue[j - 1]! + 1);
        const hi = Math.max(lo, maxPos);
        const s = lo + Math.floor(rng() * (hi - lo + 1));
        st.push(s);
        pos = s + lenJ + 1;
      }
      this.starts.push(st);
    }
    let maxKCol = 0;
    for (const c of p.cols) maxKCol = Math.max(maxKCol, c.length);
    this.maxKCol = maxKCol;
    const LW = p.h + 1;
    this.dp = new Float64Array((maxKCol + 1) * LW);
    this.choice = new Uint8Array((maxKCol + 1) * LW);
    this.pref = new Int32Array(p.h + 1);
    this.targetCol = new Uint8Array(p.h);
    this.diffRows = new Int32Array(p.h);
    this.chg = new Int32Array(2 * p.w);
    this.oldC = new Float64Array(2 * p.w);
    this.newC = new Float64Array(2 * p.w);
    this.colCost = new Float64Array(p.w);
    this.totalCost = 0;
    this.rebuildGrid();
    this.recomputeAllCosts();
  }

  rebuildGrid(): void {
    const { W, H } = this;
    this.grid.fill(E);
    for (let y = 0; y < H; y++) {
      const clue = this.p.rows[y]!;
      const st = this.starts[y]!;
      for (let j = 0; j < clue.length; j++) {
        const s = st[j]!;
        for (let c = s; c < s + clue[j]!; c++) this.grid[y * W + c] = F;
      }
    }
  }

  // Minimum Hamming distance of column x to a pattern satisfying its clue.
  // When `recover` is true, also writes the closest pattern (argmin) into
  // this.targetCol (1 = filled, 0 = empty) via DP backpointers.
  columnCost(x: number, recover: boolean): number {
    const { H } = this;
    const clue = this.p.cols[x]!;
    const k = clue.length;
    const W = this.W;
    const grid = this.grid;
    const dp = this.dp;
    const choice = this.choice;
    const pref = this.pref;
    const LW = H + 1;
    pref[0] = 0;
    for (let i = 0; i < H; i++) pref[i + 1] = pref[i]! + (grid[i * W + x] === F ? 1 : 0);
    // dp[0][i] = filled cells in [0,i) (must become empty).
    for (let i = 0; i <= H; i++) {
      dp[i] = pref[i]!;
      choice[i] = 0;
    }
    for (let j = 1; j <= k; j++) {
      const blen = clue[j - 1]!;
      const base = j * LW;
      const prev = (j - 1) * LW;
      dp[base] = Infinity;
      choice[base] = 0;
      for (let i = 1; i <= H; i++) {
        // cell i-1 empty: cost +1 if it is filled now.
        let best = dp[base + i - 1]! + (grid[(i - 1) * W + x] === F ? 1 : 0);
        let ch = 0;
        // block j-1 ends at i: occupies [i-blen, i); empty cells there cost 1.
        const s = i - blen;
        if (s >= 0) {
          const emptyInBlock = blen - (pref[i]! - pref[s]!);
          let cand: number;
          if (j === 1) {
            cand = dp[s]! + emptyInBlock;
          } else if (s >= 1) {
            const sepCost = grid[(s - 1) * W + x] === F ? 1 : 0;
            cand = dp[prev + s - 1]! + sepCost + emptyInBlock;
          } else {
            cand = Infinity;
          }
          if (cand < best) {
            best = cand;
            ch = 1;
          }
        }
        dp[base + i] = best;
        choice[base + i] = ch;
      }
    }
    const cost = dp[k * LW + H]!;
    if (recover) {
      const target = this.targetCol;
      for (let i = 0; i < H; i++) target[i] = 0;
      let j = k;
      let i = H;
      while (j > 0) {
        if (choice[j * LW + i] === 1) {
          const blen = clue[j - 1]!;
          const s = i - blen;
          for (let c = s; c < i; c++) target[c] = 1;
          i = j === 1 ? s : s - 1;
          j--;
        } else {
          i--;
        }
      }
    }
    return cost;
  }

  recomputeAllCosts(): void {
    let t = 0;
    for (let x = 0; x < this.W; x++) {
      const c = this.columnCost(x, false);
      this.colCost[x] = c;
      t += c;
    }
    this.totalCost = t;
  }

  // All valid starts for block j of row y given the other blocks.
  validStarts(y: number, j: number): { lo: number; hi: number } {
    const clue = this.p.rows[y]!;
    const st = this.starts[y]!;
    const lenJ = clue[j]!;
    const lo = j === 0 ? 0 : st[j - 1]! + clue[j - 1]! + 1;
    let hi = this.W - lenJ;
    if (j < clue.length - 1) hi = st[j + 1]! - 1 - lenJ;
    return { lo, hi };
  }

  // Attempt to move block j of row y to newS (must be a valid start).
  // Applies the move, measures the cost delta on the columns whose bits
  // change, and keeps or reverts it by the annealing rule. Returns true
  // when the move was kept. `best` tracks the best grid seen (mutated).
  attemptMove(
    y: number,
    j: number,
    newS: number,
    T: number,
    rng: () => number,
    best: { grid: Int8Array; cost: number },
  ): boolean {
    const { W } = this;
    const clue = this.p.rows[y]!;
    const lenJ = clue[j]!;
    const st = this.starts[y]!;
    const oldS = st[j]!;
    if (newS === oldS) return false;
    // Columns whose bits change: cells in exactly one of the two intervals.
    const lo = Math.min(oldS, newS);
    const hi = Math.max(oldS + lenJ, newS + lenJ);
    const chg = this.chg;
    let nChg = 0;
    for (let x = lo; x < hi; x++) {
      const inOld = x >= oldS && x < oldS + lenJ;
      const inNew = x >= newS && x < newS + lenJ;
      if (inOld !== inNew) chg[nChg++] = x;
    }
    // Apply the move to the grid.
    for (let c = oldS; c < oldS + lenJ; c++) this.grid[y * W + c] = E;
    for (let c = newS; c < newS + lenJ; c++) this.grid[y * W + c] = F;
    let oldSum = 0;
    for (let i = 0; i < nChg; i++) oldSum += this.colCost[chg[i]!]!;
    let newSum = 0;
    for (let i = 0; i < nChg; i++) {
      const nc = this.columnCost(chg[i]!, false);
      this.newC[i] = nc;
      newSum += nc;
    }
    const delta = newSum - oldSum;
    let accept = false;
    if (delta <= 0) accept = true;
    else if (rng() < Math.exp(-delta / T)) accept = true;
    if (accept) {
      st[j] = newS;
      for (let i = 0; i < nChg; i++) this.colCost[chg[i]!] = this.newC[i]!;
      this.totalCost += delta;
      if (this.totalCost < best.cost) {
        best.cost = this.totalCost;
        best.grid = this.grid.slice();
        if (best.cost === 0) return true;
      }
      return true;
    }
    // Revert the grid.
    for (let c = newS; c < newS + lenJ; c++) this.grid[y * W + c] = E;
    for (let c = oldS; c < oldS + lenJ; c++) this.grid[y * W + c] = F;
    return false;
  }

  // Targeted (min-conflicts) move: pick a violated column, recover its
  // closest valid pattern, pick a row whose cell differs, and move a block
  // in that row so the cell matches. Returns true when a move was attempted.
  targetedMove(T: number, rng: () => number, best: { grid: Int8Array; cost: number }): boolean {
    const { W, H } = this;
    // Pick a violated column (a few random tries).
    let x = -1;
    for (let t = 0; t < 8; t++) {
      const c = Math.floor(rng() * W);
      if (this.colCost[c]! > 0) {
        x = c;
        break;
      }
    }
    if (x < 0) return false;
    this.columnCost(x, true);
    const target = this.targetCol;
    // Rows whose cell differs from the target pattern.
    const diff = this.diffRows;
    let nDiff = 0;
    for (let y = 0; y < H; y++) {
      const cur = this.grid[y * W + x] === F ? 1 : 0;
      if (cur !== target[y]!) diff[nDiff++] = y;
    }
    if (nDiff === 0) return false;
    const y = diff[Math.floor(rng() * nDiff)]!;
    const want = target[y]!;
    const clue = this.p.rows[y]!;
    if (clue.length === 0) return false;
    const st = this.starts[y]!;
    if (want === 1) {
      // Cell must become filled: find a block that can cover x, nearest first.
      let bestJ = -1;
      let bestS = -1;
      let bestD = Infinity;
      for (let j = 0; j < clue.length; j++) {
        const lenJ = clue[j]!;
        const { lo, hi } = this.validStarts(y, j);
        const sLo = Math.max(lo, x - lenJ + 1);
        const sHi = Math.min(hi, x);
        if (sLo > sHi) continue;
        const cur = st[j]!;
        const s = cur < sLo ? sLo : cur > sHi ? sHi : cur;
        const d = Math.abs(s - cur);
        if (d < bestD) {
          bestD = d;
          bestJ = j;
          bestS = s;
        }
      }
      if (bestJ < 0) return false;
      return this.attemptMove(y, bestJ, bestS, T, rng, best);
    }
    // Cell must become empty: move the block covering x away, nearest first.
    for (let j = 0; j < clue.length; j++) {
      const lenJ = clue[j]!;
      const s = st[j]!;
      if (x < s || x >= s + lenJ) continue;
      const { lo, hi } = this.validStarts(y, j);
      // New start must end at or before x, or start after x.
      const cands: number[] = [];
      const left = Math.min(hi, x - lenJ);
      if (left >= lo) cands.push(left);
      const right = Math.max(lo, x + 1);
      if (right <= hi) cands.push(right);
      if (cands.length === 0) return false;
      let pick = cands[0]!;
      if (cands.length > 1 && Math.abs(cands[1]! - s) < Math.abs(pick - s)) pick = cands[1]!;
      return this.attemptMove(y, j, pick, T, rng, best);
    }
    return false;
  }

  // Random move: a random block steps +-1 or jumps to a random valid start.
  randomMove(T: number, rng: () => number, best: { grid: Int8Array; cost: number }): boolean {
    const { H } = this;
    const y = Math.floor(rng() * H);
    const clue = this.p.rows[y]!;
    if (clue.length === 0) return false;
    const j = Math.floor(rng() * clue.length);
    const st = this.starts[y]!;
    const oldS = st[j]!;
    const { lo, hi } = this.validStarts(y, j);
    if (lo >= hi) return false;
    let newS: number;
    if (rng() < 0.7) {
      const step = rng() < 0.5 ? -1 : 1;
      newS = oldS + step;
      if (newS < lo || newS > hi) newS = oldS - step;
      if (newS < lo || newS > hi) return false;
    } else {
      newS = lo + Math.floor(rng() * (hi - lo + 1));
      if (newS === oldS) return false;
    }
    return this.attemptMove(y, j, newS, T, rng, best);
  }

  // Run annealing for a fixed iteration budget. Returns the best grid found
  // (rows clue-exact) and its cost. `onTick` (optional) reports progress
  // for experiments; it never affects decisions.
  run(
    iterations: number,
    seed: number,
    onTick?: (it: number, cost: number, best: number) => void,
    targetedFrac: number = 0.75,
    T0: number = 3.0,
  ): { grid: Int8Array; cost: number } {
    const rng = mulberry32(seed ^ 0x9e3779b9);
    const best = { grid: this.grid.slice(), cost: this.totalCost };
    if (best.cost === 0) return { grid: best.grid, cost: 0 };
    const T1 = 0.02;
    const logRatio = Math.log(T1 / T0);
    const tickEvery = Math.max(1, Math.floor(iterations / 20));
    for (let it = 0; it < iterations; it++) {
      if (this.totalCost === 0) break;
      const T = T0 * Math.exp((logRatio * it) / iterations);
      if (rng() < targetedFrac) {
        if (!this.targetedMove(T, rng, best)) this.randomMove(T, rng, best);
      } else this.randomMove(T, rng, best);
      if (onTick !== undefined && it % tickEvery === 0) onTick(it, this.totalCost, best.cost);
      if (best.cost === 0) break;
    }
    return { grid: best.grid, cost: best.cost };
  }
}

function sumTail(clue: number[], from: number): number {
  let s = 0;
  for (let j = from; j < clue.length; j++) s += clue[j]! + 1;
  return s;
}

// ---------------------------------------------------------------------------
// Parsing + main
// ---------------------------------------------------------------------------

export function parsePuzzle(id: string, text: string): Puzzle {
  const lines = text.split('\n');
  const [wStr, hStr] = lines[0]!.trim().split(/\s+/);
  const w = Number(wStr);
  const h = Number(hStr);
  const parseClue = (s: string): number[] => {
    const t = s.trim();
    if (t === '0' || t === '') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows: number[][] = [];
  for (let y = 0; y < h; y++) rows.push(parseClue(lines[1 + y] ?? '0'));
  const cols: number[][] = [];
  for (let x = 0; x < w; x++) cols.push(parseClue(lines[1 + h + x] ?? '0'));
  return { id, w, h, rows, cols, text };
}

function gridToText(grid: Int8Array, w: number, h: number): string {
  const out: string[] = [];
  for (let y = 0; y < h; y++) {
    let row = '';
    for (let x = 0; x < w; x++) row += grid[y * w + x] === F ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

function main(): void {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(I).sort();
  // Global work budget (line solves) shared across the set, so one hard
  // puzzle cannot starve the rest. Per-puzzle budgets below draw from it.
  const globalBudget = { left: 1500000 };
  // Global annealing budget (iterations) shared across the set, so the
  // lottery tickets cannot push the total run near the 60 s wall. Mediums
  // draw first (their annealer gets much closer to cost 0 than the big
  // puzzles'), big puzzles share what is left.
  const globalSa = { left: 400000 };
  for (const id of ids) {
    const text = readFileSync(join(I, id, 'puzzle.txt'), 'utf8');
    const p = parsePuzzle(id, text);
    const solver = new Solver(p);
    const n = p.w * p.h;
    // Per-puzzle line-solve budget from the global pool. Big puzzles get
    // only a token DFS budget: exact search cannot move there (see study
    // section 7), so the work goes to the annealing lottery ticket instead.
    // Mediums are capped at 250k: easy ones solve well under 100k (practice
    // i005: 73k), hard draws need millions and are cut off early instead.
    const want = n <= 800 ? 400000 : n <= 2600 ? 250000 : 5000;
    const initialLocal = Math.min(want, globalBudget.left);
    const budget = { left: initialLocal };
    const { grid, status } = solver.solvePuzzle(budget);
    globalBudget.left -= initialLocal - budget.left;
    let finalGrid = grid;
    let finalStatus = status;
    // Annealing lottery ticket for puzzles the DFS could not finish
    // (medium-hard draws and the big ones). Random moves only (measured
    // best on the practice set: targeted min-conflicts moves were slower
    // and reached a higher cost), a fixed iteration budget, deterministic
    // seed. It scores only if it reaches cost 0; otherwise the answer
    // still scores 0 for that instance, same as the DFS partial grid.
    // Mediums get more iterations: their per-iteration cost is lower and
    // the annealer gets much closer there (cost ~100) than on the big
    // puzzles (~200+).
    if (n > 800 && status !== 'solved-dfs' && status !== 'solved-probe' && status !== 'solved-propagate') {
      const seed = hashString(text);
      const annealer = new Annealer(p, seed);
      const wantIters = n <= 2600 ? 250000 : 60000;
      const iters = Math.min(wantIters, globalSa.left);
      globalSa.left -= iters;
      const res = annealer.run(iters, seed, undefined, 0, 6.0);
      if (res.cost === 0) {
        finalGrid = res.grid;
        finalStatus = 'solved-anneal';
      } else {
        finalGrid = res.grid;
        finalStatus = `anneal-cost-${res.cost}`;
      }
    }
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), gridToText(finalGrid, p.w, p.h));
    const unknownLeft = solver.countUnknown(finalGrid);
    process.stderr.write(
      `${id} ${p.w}x${p.h} status=${finalStatus} work=${solver.work} nodes=${solver.nodes} unknown=${unknownLeft}\n`,
    );
  }
}

// Run only when executed directly (node main.ts), not when imported by a
// test harness.
if (process.argv[1] !== undefined && process.argv[1].endsWith('main.ts')) main();
