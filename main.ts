// Nonogram solver, written from scratch for the make.fun nonogram-solver-01 bounty.
// Strategy: exact line solving by forward/backward dynamic programming over block
// placements, iterated to a fixed point; full probing at shallow depth; depth-first
// search branching on whole-line placements when a line has few consistent
// placements, otherwise on the most uncertain single cell (by placement marginals).
// All budgets are counts of propagation steps, never wall-clock time, so two runs
// on the same input produce byte-identical output. Standard library only.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---------------------------------------------------------------- parsing
function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const parts = lines[0].trim().split(/\s+/).map(Number);
  const W = parts[0];
  const H = parts[1];
  const clueOf = (l) => {
    const t = (l || '').trim();
    if (t === '' || t === '0') return [];
    return t.split(/\s+/).map(Number).filter((n) => Number.isFinite(n) && n > 0);
  };
  const rows = [];
  const cols = [];
  for (let y = 0; y < H; y++) rows.push(clueOf(lines[1 + y]));
  for (let x = 0; x < W; x++) cols.push(clueOf(lines[1 + H + x]));
  return { W, H, rows, cols };
}

function cluesOfLine(grid, W, H, isRow, idx) {
  const out = [];
  let run = 0;
  const n = isRow ? W : H;
  for (let i = 0; i < n; i++) {
    const c = isRow ? grid[idx * W + i] : grid[i * W + idx];
    if (c === FILLED) run++;
    else if (run > 0) { out.push(run); run = 0; }
  }
  if (run > 0) out.push(run);
  return out;
}

function verifyGrid(p, grid) {
  for (let y = 0; y < p.H; y++) {
    const a = cluesOfLine(grid, p.W, p.H, true, y);
    const b = p.rows[y];
    if (a.length !== b.length) return false;
    for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  }
  for (let x = 0; x < p.W; x++) {
    const a = cluesOfLine(grid, p.W, p.H, false, x);
    const b = p.cols[x];
    if (a.length !== b.length) return false;
    for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  }
  return true;
}

// ---------------------------------------------------------------- solver
class Solver {
  constructor(p) {
    this.p = p;
    this.W = p.W;
    this.H = p.H;
    this.nodes = 0;          // propagation calls spent on this puzzle
    this.work = 0;           // line solves spent on this puzzle
    this.nodeLimit = 0;      // set by caller (work budget, in line solves)
    this.outOfBudget = false;
    const maxL = Math.max(p.W, p.H);
    let maxK = 0;
    for (const c of p.rows) maxK = Math.max(maxK, c.length);
    for (const c of p.cols) maxK = Math.max(maxK, c.length);
    this.maxL = maxL;
    this.maxK = maxK;
    // Reused scratch buffers (single-threaded, line solving never re-enters).
    this.fwd = new Uint8Array((maxK + 1) * (maxL + 1));
    this.bwd = new Uint8Array((maxK + 1) * (maxL + 2));
    this.prefF = new Int32Array(maxL + 1);
    this.prefE = new Int32Array(maxL + 1);
    this.lineBuf = new Int8Array(maxL);
    this.lineOut = new Int8Array(maxL);
    this.canEmpty = new Uint8Array(maxL);
    this.fillMark = new Int32Array(maxL + 1);
    this.fwdC = new Float64Array((maxK + 1) * (maxL + 1));
    this.bwdC = new Float64Array((maxK + 1) * (maxL + 2));
  }

  // Exact line solve: buf[0..L) holds UNKNOWN/FILLED/EMPTY, clue is the block
  // list. Writes forced values into out[0..L) (UNKNOWN where not forced).
  // Returns false on contradiction.
  solveLine(buf, L, clue, out) {
    const k = clue.length;
    const prefF = this.prefF;
    const prefE = this.prefE;
    prefF[0] = 0; prefE[0] = 0;
    for (let i = 0; i < L; i++) {
      prefF[i + 1] = prefF[i] + (buf[i] === FILLED ? 1 : 0);
      prefE[i + 1] = prefE[i] + (buf[i] === EMPTY ? 1 : 0);
    }
    const fwd = this.fwd;
    const W1 = L + 1;
    // fwd[j*W1+i]: first j blocks fit inside cells [0, i).
    for (let i = 0; i <= L; i++) fwd[i] = prefF[i] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * W1;
      const prev = (j - 1) * W1;
      fwd[base] = 0;
      for (let i = 1; i <= L; i++) {
        let ok = 0;
        if (buf[i - 1] !== FILLED && fwd[base + i - 1]) ok = 1;
        else {
          const s = i - len;
          if (s >= 0 && prefE[i] - prefE[s] === 0) {
            if (j === 1) { if (fwd[s]) ok = 1; }
            else if (s >= 1 && buf[s - 1] !== FILLED && fwd[prev + s - 1]) ok = 1;
          }
        }
        fwd[base + i] = ok;
      }
    }
    if (!fwd[k * W1 + L]) return false;
    const bwd = this.bwd;
    const W2 = L + 2;
    // bwd[j*W2+i]: blocks j..k-1 fit inside cells [i, L).
    for (let i = 0; i <= L; i++) bwd[k * W2 + i] = prefF[L] - prefF[i] === 0 ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      const base = j * W2;
      const next = (j + 1) * W2;
      bwd[base + L] = 0;
      bwd[base + L + 1] = 0;
      for (let i = L - 1; i >= 0; i--) {
        let ok = 0;
        if (buf[i] !== FILLED && bwd[base + i + 1]) ok = 1;
        else {
          const e = i + len;
          if (e <= L && prefE[e] - prefE[i] === 0) {
            if (j === k - 1) { if (bwd[k * W2 + e]) ok = 1; }
            else if (e < L && buf[e] !== FILLED && bwd[next + e + 1]) ok = 1;
          }
        }
        bwd[base + i] = ok;
      }
    }
    const canEmpty = this.canEmpty;
    for (let c = 0; c < L; c++) {
      if (buf[c] === FILLED) { canEmpty[c] = 0; continue; }
      let e = 0;
      for (let j = 0; j <= k; j++) {
        if (fwd[j * W1 + c] && bwd[j * W2 + c + 1]) { e = 1; break; }
      }
      canEmpty[c] = e;
    }
    const fillMark = this.fillMark;
    for (let i = 0; i <= L; i++) fillMark[i] = 0;
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      for (let s = 0; s + len <= L; s++) {
        if (prefE[s + len] - prefE[s] !== 0) continue;
        const left = j === 0 ? !!fwd[s] : (s >= 1 && buf[s - 1] !== FILLED && !!fwd[j * W1 + s - 1]);
        if (!left) continue;
        const e = s + len;
        const right = j === k - 1 ? !!bwd[k * W2 + e] : (e < L && buf[e] !== FILLED && !!bwd[(j + 1) * W2 + e + 1]);
        if (!right) continue;
        fillMark[s]++;
        fillMark[e]--;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += fillMark[c];
      const f = run > 0;
      const e = canEmpty[c] === 1;
      if (!f && !e) return false;
      if (buf[c] !== UNKNOWN) out[c] = buf[c];
      else out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
    }
    return true;
  }

  // Count consistent placements of a line, capped at cap (returns cap+1 if
  // more). Also fills fwdC/bwdC count tables for marginal computation.
  countPlacements(buf, L, clue, cap) {
    const k = clue.length;
    const prefF = this.prefF;
    const prefE = this.prefE;
    prefF[0] = 0; prefE[0] = 0;
    for (let i = 0; i < L; i++) {
      prefF[i + 1] = prefF[i] + (buf[i] === FILLED ? 1 : 0);
      prefE[i + 1] = prefE[i] + (buf[i] === EMPTY ? 1 : 0);
    }
    const fc = this.fwdC;
    const W1 = L + 1;
    for (let i = 0; i <= L; i++) fc[i] = prefF[i] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * W1;
      const prev = (j - 1) * W1;
      fc[base] = 0;
      for (let i = 1; i <= L; i++) {
        let v = 0;
        if (buf[i - 1] !== FILLED) v += fc[base + i - 1];
        const s = i - len;
        if (s >= 0 && prefE[i] - prefE[s] === 0) {
          if (j === 1) v += fc[s];
          else if (s >= 1 && buf[s - 1] !== FILLED) v += fc[prev + s - 1];
        }
        fc[base + i] = v > cap ? cap + 1 : v;
      }
    }
    const total = fc[k * W1 + L];
    if (total === 0) return 0;
    const bc = this.bwdC;
    const W2 = L + 2;
    for (let i = 0; i <= L; i++) bc[k * W2 + i] = prefF[L] - prefF[i] === 0 ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      const base = j * W2;
      const next = (j + 1) * W2;
      bc[base + L] = 0;
      bc[base + L + 1] = 0;
      for (let i = L - 1; i >= 0; i--) {
        let v = 0;
        if (buf[i] !== FILLED) v += bc[base + i + 1];
        const e = i + len;
        if (e <= L && prefE[e] - prefE[i] === 0) {
          if (j === k - 1) v += bc[k * W2 + e];
          else if (e < L && buf[e] !== FILLED) v += bc[next + e + 1];
        }
        bc[base + i] = v > cap ? cap + 1 : v;
      }
    }
    return total > cap ? cap + 1 : total;
  }

  // Marginal probability (capped-count based) that cell c of the line is
  // filled, using the fwdC/bwdC tables filled by countPlacements.
  marginal(buf, L, clue, c, total) {
    const k = clue.length;
    const W1 = L + 1;
    const W2 = L + 2;
    const fc = this.fwdC;
    const bc = this.bwdC;
    let num = 0;
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      for (let s = Math.max(0, c - len + 1); s <= c && s + len <= L; s++) {
        if (buf[s] === EMPTY) continue;
        let ok = true;
        for (let t = s; t < s + len; t++) if (buf[t] === EMPTY) { ok = false; break; }
        if (!ok) continue;
        const left = j === 0 ? fc[s] : (s >= 1 && buf[s - 1] !== FILLED ? fc[j * W1 + s - 1] : 0);
        if (!left) continue;
        const e = s + len;
        const right = j === k - 1 ? bc[k * W2 + e] : (e < L && buf[e] !== FILLED ? bc[(j + 1) * W2 + e + 1] : 0);
        if (!right) continue;
        num += left * right;
        if (num > total) return 1;
      }
    }
    return total > 0 ? num / total : 0.5;
  }

  // Enumerate consistent placements of a line (as arrays of block starts),
  // up to limit+1 entries. Returns null if more than limit exist.
  enumPlacements(buf, L, clue, limit) {
    const k = clue.length;
    const out = [];
    const starts = new Int32Array(k);
    let steps = 0;
    let aborted = false;
    // Suffix minimum length needed for blocks j..k-1 (blocks + separators).
    const suf = new Int32Array(k + 1);
    for (let j = k - 1; j >= 0; j--) suf[j] = suf[j + 1] + clue[j] + (j + 1 < k ? 1 : 0);
    function rec(j, pos) {
      if (out.length > limit || aborted) return;
      if (++steps > 30000) { aborted = true; return; }
      if (j === k) {
        // Cells from the separator just after the last block onward must
        // hold no filled cell (pos-1 is that separator when k > 0).
        const from = k > 0 ? pos - 1 : pos;
        for (let i = from; i < L; i++) if (buf[i] === FILLED) return;
        out.push(Array.from(starts));
        return;
      }
      // The separator cell before this block (pos-1) must not be filled.
      if (j > 0 && buf[pos - 1] === FILLED) return;
      const len = clue[j];
      const last = L - suf[j];
      for (let s = pos; s <= last; s++) {
        // Gap [pos, s) must hold no filled cell; separator before block ok.
        let bad = false;
        for (let i = pos; i < s; i++) if (buf[i] === FILLED) { bad = true; break; }
        if (bad) break; // any later s only extends the gap over that filled cell
        if (s > pos && buf[s - 1] === FILLED) continue;
        for (let i = s; i < s + len; i++) if (buf[i] === EMPTY) { bad = true; break; }
        if (bad) continue;
        starts[j] = s;
        rec(j + 1, s + len + 1);
        if (out.length > limit) return;
      }
    }
    rec(0, 0);
    if (aborted) return null;
    return out.length > limit ? null : out;
  }

  // Copy one line of grid into lineBuf; returns its length.
  readLine(grid, isRow, idx) {
    const { W, H } = this;
    if (isRow) {
      for (let x = 0; x < W; x++) this.lineBuf[x] = grid[idx * W + x];
      return W;
    }
    for (let y = 0; y < H; y++) this.lineBuf[y] = grid[y * W + idx];
    return H;
  }

  // Propagate grid to a fixed point. rowDirty/colDirty are Uint8Array flags
  // (null = all dirty). Returns 'solved' | 'stuck' | 'contradiction'.
  // Each call counts as one node of work.
  propagate(grid, rowDirty, colDirty) {
    this.nodes++;
    if (this.nodes > this.nodeLimit) { this.outOfBudget = true; return 'stuck'; }
    const { W, H, p } = this;
    const rD = rowDirty || new Uint8Array(H).fill(1);
    const cD = colDirty || new Uint8Array(W).fill(1);
    let unknown = 0;
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) unknown++;
    if (unknown === 0) return verifyGrid(p, grid) ? 'solved' : 'contradiction';
    for (let round = 0; round < 10000; round++) {
      let moved = false;
      for (let y = 0; y < H; y++) {
        if (!rD[y]) continue;
        rD[y] = 0;
        const L = this.readLine(grid, true, y);
        let unk = 0;
        for (let x = 0; x < L; x++) if (this.lineBuf[x] === UNKNOWN) unk++;
        if (unk === 0) continue;
        if (++this.work > this.nodeLimit) { this.outOfBudget = true; return 'stuck'; }
        if (!this.solveLine(this.lineBuf, L, p.rows[y], this.lineOut)) return 'contradiction';
        let ch = 0;
        for (let x = 0; x < W; x++) {
          if (this.lineOut[x] !== this.lineBuf[x]) { grid[y * W + x] = this.lineOut[x]; cD[x] = 1; ch++; }
        }
        if (ch > 0) moved = true;
      }
      for (let x = 0; x < W; x++) {
        if (!cD[x]) continue;
        cD[x] = 0;
        const L = this.readLine(grid, false, x);
        let unk = 0;
        for (let y = 0; y < L; y++) if (this.lineBuf[y] === UNKNOWN) unk++;
        if (unk === 0) continue;
        if (++this.work > this.nodeLimit) { this.outOfBudget = true; return 'stuck'; }
        if (!this.solveLine(this.lineBuf, L, p.cols[x], this.lineOut)) return 'contradiction';
        let ch = 0;
        for (let y = 0; y < L; y++) {
          if (this.lineOut[y] !== this.lineBuf[y]) { grid[y * W + x] = this.lineOut[y]; rD[y] = 1; ch++; }
        }
        if (ch > 0) moved = true;
      }
      if (!moved) break;
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
    return verifyGrid(p, grid) ? 'solved' : 'contradiction';
  }

  // Trial: copy grid, set cell, propagate. Returns {status, grid}.
  trial(grid, cell, value) {
    const g = grid.slice();
    g[cell] = value;
    const { W, H } = this;
    const rD = new Uint8Array(H);
    const cD = new Uint8Array(W);
    rD[(cell / W) | 0] = 1;
    cD[cell % W] = 1;
    const status = this.propagate(g, rD, cD);
    return { status, grid: g };
  }

  // Probing: every unknown cell is tried both ways with propagation; a
  // contradicting value is ruled out (the other trial's deductions are
  // kept), and cells both trials agree on are kept. Repeats passes until
  // a pass moves nothing. Mutates grid.
  // Returns 'solved' | 'stuck' | 'contradiction' | 'budget'.
  probe(grid) {
    const { W, H } = this;
    for (let pass = 0; pass < 4; pass++) {
      let anyChange = false;
      for (let cell = 0; cell < grid.length; cell++) {
        if (this.outOfBudget) return 'budget';
        if (grid[cell] !== UNKNOWN) continue;
        const a = this.trial(grid, cell, FILLED);
        if (this.outOfBudget) return 'budget';
        if (a.status === 'solved') { grid.set(a.grid); return 'solved'; }
        const b = this.trial(grid, cell, EMPTY);
        if (this.outOfBudget) return 'budget';
        if (b.status === 'solved' && a.status === 'contradiction') { grid.set(b.grid); return 'solved'; }
        if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
        if (a.status === 'contradiction') { grid.set(b.grid); anyChange = true; }
        else if (b.status === 'contradiction') { grid.set(a.grid); anyChange = true; }
        else {
          const rD = new Uint8Array(H);
          const cD = new Uint8Array(W);
          let changed = false;
          for (let i = 0; i < grid.length; i++) {
            if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
              grid[i] = a.grid[i]; changed = true;
              rD[(i / W) | 0] = 1; cD[i % W] = 1;
            }
          }
          if (changed) {
            anyChange = true;
            const st = this.propagate(grid, rD, cD);
            if (this.outOfBudget) return 'budget';
            if (st === 'solved') return 'solved';
            if (st === 'contradiction') return 'contradiction';
          }
        }
      }
      if (!anyChange) break;
    }
    return 'stuck';
  }

  // Choose the branching line: the row/column with the fewest unknown cells.
  // Returns {isRow, idx, unk} or null when no unknown cell exists.
  pickLine(grid) {
    const { W, H } = this;
    let best = null;
    let bestUnk = Infinity;
    for (let y = 0; y < H; y++) {
      let unk = 0;
      for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) unk++;
      if (unk > 0 && unk < bestUnk) { bestUnk = unk; best = { isRow: true, idx: y, unk }; if (unk === 1) return best; }
    }
    for (let x = 0; x < W; x++) {
      let unk = 0;
      for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) unk++;
      if (unk > 0 && unk < bestUnk) { bestUnk = unk; best = { isRow: false, idx: x, unk }; if (unk === 1) return best; }
    }
    return best;
  }

  // Depth-first search from a grid. rD/cD are the dirty lines to propagate
  // first (null = all lines, used only at the root). Returns a solved grid
  // or null.
  dfs(grid, depth, rD, cD) {
    if (this.outOfBudget) return null;
    const status = this.propagate(grid, rD, cD);
    if (this.outOfBudget) return null;
    if (status === 'solved') return grid;
    if (status === 'contradiction') return null;
    // Full probing: on these dense random puzzles it collapses the
    // search tree outright (a plain depth-first search thrashes), and
    // each trial is cheap because propagation is dirty-limited. It is
    // always run at the root -- one probe pass can settle a whole
    // 50x45 puzzle -- and deeper in the tree while the grid is
    // constrained enough for it to pay off. Near the root of a 60x70
    // puzzle almost nothing is settled, so a probe pass settles ~1 cell
    // per tens of thousands of line solves and is skipped there until
    // branching has constrained the grid.
    let unk = 0;
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) unk++;
    if (depth === 0 || unk <= 3000) {
      const ps = this.probe(grid);
      if (this.outOfBudget) return null;
      if (ps === 'solved') return grid;
      if (ps === 'contradiction') return null;
    }
    const pick = this.pickLine(grid);
    if (!pick) return verifyGrid(this.p, grid) ? grid : null;
    const { W, H, p } = this;
    const L = this.readLine(grid, pick.isRow, pick.idx);
    const buf = this.lineBuf.slice(0, L);
    const clue = pick.isRow ? p.rows[pick.idx] : p.cols[pick.idx];
    // Branch on whole-line placements when there are few of them.
    const placements = this.enumPlacements(buf, L, clue, 48);
    if (placements !== null && placements.length > 1) {
      for (const starts of placements) {
        if (this.outOfBudget) return null;
        const g = grid.slice();
        // Apply the placement to the line.
        const filled = new Uint8Array(L);
        for (let j = 0; j < clue.length; j++) {
          for (let t = 0; t < clue[j]; t++) filled[starts[j] + t] = 1;
        }
        const rDc = new Uint8Array(H);
        const cDc = new Uint8Array(W);
        if (pick.isRow) {
          for (let x = 0; x < L; x++) if (g[pick.idx * W + x] === UNKNOWN) { g[pick.idx * W + x] = filled[x] ? FILLED : EMPTY; cDc[x] = 1; }
        } else {
          for (let y = 0; y < L; y++) if (g[y * W + pick.idx] === UNKNOWN) { g[y * W + pick.idx] = filled[y] ? FILLED : EMPTY; rDc[y] = 1; }
        }
        const r = this.dfs(g, depth + 1, rDc, cDc);
        if (r) return r;
      }
      return null;
    }
    if (placements !== null && placements.length === 1) {
      // Only one placement fits: it is forced (line solver should have found
      // it, but apply defensively and recurse).
      const starts = placements[0];
      const filled = new Uint8Array(L);
      for (let j = 0; j < clue.length; j++) for (let t = 0; t < clue[j]; t++) filled[starts[j] + t] = 1;
      const rDc = new Uint8Array(H);
      const cDc = new Uint8Array(W);
      if (pick.isRow) {
        for (let x = 0; x < L; x++) if (grid[pick.idx * W + x] === UNKNOWN) { grid[pick.idx * W + x] = filled[x] ? FILLED : EMPTY; cDc[x] = 1; }
      } else {
        for (let y = 0; y < L; y++) if (grid[y * W + pick.idx] === UNKNOWN) { grid[y * W + pick.idx] = filled[y] ? FILLED : EMPTY; rDc[y] = 1; }
      }
      return this.dfs(grid, depth + 1, rDc, cDc);
    }
    // Too many placements: branch on one cell of the line, the one whose
    // fill marginal is closest to one half; try the likelier value first.
    const total = this.countPlacements(buf, L, clue, 100000);
    let bestCell = -1;
    let bestScore = Infinity;
    let bestMarg = 0.5;
    for (let i = 0; i < L; i++) {
      if (buf[i] !== UNKNOWN) continue;
      const m = total > 0 ? this.marginal(buf, L, clue, i, total) : 0.5;
      const s = Math.abs(m - 0.5);
      if (s < bestScore) { bestScore = s; bestCell = i; bestMarg = m; }
    }
    if (bestCell < 0) return null;
    const cell = pick.isRow ? pick.idx * W + bestCell : bestCell * W + pick.idx;
    const order = bestMarg >= 0.5 ? [FILLED, EMPTY] : [EMPTY, FILLED];
    for (const v of order) {
      if (this.outOfBudget) return null;
      const g = grid.slice();
      g[cell] = v;
      const rDc = new Uint8Array(H);
      const cDc = new Uint8Array(W);
      rDc[(cell / W) | 0] = 1;
      cDc[cell % W] = 1;
      const r = this.dfs(g, depth + 1, rDc, cDc);
      if (r) return r;
    }
    return null;
  }

  // Best-effort completion of a partial grid: fill each row with its first
  // consistent placement (row clues satisfied; columns may not be).
  completeRows(grid) {
    const { W, H, p } = this;
    const out = grid.slice();
    for (let y = 0; y < H; y++) {
      const L = this.readLine(out, true, y);
      const buf = this.lineBuf.slice(0, L);
      const clue = p.rows[y];
      const placements = this.enumPlacements(buf, L, clue, 1);
      if (placements && placements.length > 0) {
        const starts = placements[0];
        const filled = new Uint8Array(L);
        for (let j = 0; j < clue.length; j++) for (let t = 0; t < clue[j]; t++) filled[starts[j] + t] = 1;
        for (let x = 0; x < L; x++) out[y * W + x] = filled[x] ? FILLED : EMPTY;
      } else {
        for (let x = 0; x < L; x++) if (out[y * W + x] === UNKNOWN) out[y * W + x] = EMPTY;
      }
    }
    return out;
  }

  solve(nodeLimit) {
    this.nodeLimit = nodeLimit;
    this.nodes = 0;
    this.work = 0;
    this.outOfBudget = false;
    const grid = new Int8Array(this.W * this.H);
    const found = this.dfs(grid, 0);
    if (found && verifyGrid(this.p, found)) return { grid: found, solved: true, nodes: this.nodes, work: this.work };
    // Fallback: best-effort complete grid (valid format, may score 0).
    const base = new Int8Array(this.W * this.H);
    this.outOfBudget = false;
    this.nodeLimit = this.work + 100000;
    this.propagate(base);
    const done = this.completeRows(base);
    return { grid: done, solved: false, nodes: this.nodes, work: this.work };
  }
}

// ---------------------------------------------------------------- driver
function gridText(p, grid) {
  const lines = [];
  for (let y = 0; y < p.H; y++) {
    let s = '';
    for (let x = 0; x < p.W; x++) s += grid[y * p.W + x] === FILLED ? '#' : '.';
    lines.push(s);
  }
  return lines.join('\n') + '\n';
}

function main() {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(I).sort();
  const puzzles = [];
  for (const id of ids) {
    const p = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
    puzzles.push({ id, p });
  }
  // Work budget (line solves): per puzzle, proportional to its cells
  // with a floor and a cap, so the puzzles that can be solved get what
  // they need and the huge ones cannot eat the whole run.
  // Deterministic: no clock anywhere.
  const budgets = puzzles.map(({ p }) => {
    const cells = p.W * p.H;
    return Math.min(150000, Math.max(40000, cells * 45));
  });
  const results = new Map();
  for (let i = 0; i < puzzles.length; i++) {
    const { id, p } = puzzles[i];
    const solver = new Solver(p);
    const r = solver.solve(budgets[i]);
    results.set(id, r);
  }
  // Second pass over unsolved puzzles with any leftover budget, in order.
  // (Leftover = per-puzzle budget minus nodes actually spent.)
  let leftover = 0;
  for (let i = 0; i < puzzles.length; i++) {
    const r = results.get(puzzles[i].id);
    if (!r.solved) leftover += Math.max(0, budgets[i] - r.work);
  }
  if (leftover > 0) {
    for (let i = 0; i < puzzles.length && leftover > 0; i++) {
      const r = results.get(puzzles[i].id);
      if (r.solved) continue;
      const extra = Math.min(leftover, 150000);
      const solver = new Solver(puzzles[i].p);
      const r2 = solver.solve(budgets[i] + extra);
      leftover -= extra;
      if (r2.solved) results.set(puzzles[i].id, r2);
    }
  }
  for (const { id, p } of puzzles) {
    const r = results.get(id);
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), gridText(p, r.grid));
  }
}

main();
