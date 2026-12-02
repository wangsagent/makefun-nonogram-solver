// Nonogram solver: exact line DP propagation + probing + depth-first search.
//
// A grid cell is -1 unknown, 0 empty, 1 filled. Each line (row or column) is
// solved exactly by a prefix/suffix dynamic program over its block clue: a cell
// is forced when every placement consistent with the known cells agrees on it.
// Propagation runs lines to a fixed point. Probing then tries each unknown cell
// both ways and keeps the value the other side rules out. When that stalls,
// search branches: on a line with few consistent placements it tries each
// placement, otherwise it branches on the cell whose placement share is
// closest to even, likelier value first. All work budgets are counted in
// deterministic units (line solves), never wall-clock time, so two runs write
// identical bytes.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Deterministic work budgets, counted in line-solve calls. Probing gets a
// smaller share; search gets the rest. A puzzle that exhausts its search
// budget is emitted in the stated format with its unknowns left empty.
const PROBE_WORK_CAP = 150000;
const PROBE_STRONG_WORK_CAP = 500000;
const SEARCH_WORK_CAP = 600000;
const ANNEAL_ATTEMPTS = 4;
const ANNEAL_FLIPS_PER_ATTEMPT = 200000;
const COUNT_CAP = 4096;
const PLACEMENT_BRANCH_MAX = 32;

interface Puzzle {
  w: number;
  h: number;
  rows: number[][];
  cols: number[][];
}

function parseClue(line: string | undefined): number[] {
  const t = (line ?? '').trim();
  if (t === '' || t === '0') return [];
  return t.split(/\s+/).map(Number);
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.split('\n');
  const parts = lines[0]!.trim().split(/\s+/);
  const w = Number(parts[0]);
  const h = Number(parts[1]);
  const rows: number[][] = [];
  const cols: number[][] = [];
  for (let r = 0; r < h; r++) rows.push(parseClue(lines[1 + r]));
  for (let c = 0; c < w; c++) cols.push(parseClue(lines[1 + h + c]));
  return { w, h, rows, cols };
}

// ---------------------------------------------------------------------------
// Shared scratch, grown on demand. All of it is single-threaded working
// memory: every function below refills what it reads before it reads it.
// ---------------------------------------------------------------------------

let scratchPref = new Uint8Array(0);
let scratchSuff = new Uint8Array(0);
let scratchNeed = 0;
let scratchNoFill = new Int16Array(0);
let scratchNoEmpty = new Int16Array(0);
let scratchFillable = new Uint8Array(0);
let scratchLen = 0;
let scratchCountFwd = new Int32Array(0);
let scratchCountBwd = new Int32Array(0);
let scratchCountNeed = 0;
let scratchFillCount = new Int32Array(0);

function ensureScratch(need: number, len: number): void {
  if (scratchNeed < need) {
    scratchPref = new Uint8Array(need);
    scratchSuff = new Uint8Array(need);
    scratchNeed = need;
  }
  if (scratchLen < len) {
    scratchNoFill = new Int16Array(len);
    scratchNoEmpty = new Int16Array(len);
    scratchFillable = new Uint8Array(len);
    scratchFillCount = new Int32Array(len);
    scratchLen = len;
  }
  if (scratchCountNeed < need) {
    scratchCountFwd = new Int32Array(need);
    scratchCountBwd = new Int32Array(need);
    scratchCountNeed = need;
  }
}

function fillPrefixSums(cells: Int8Array, n: number): void {
  const noFill = scratchNoFill;
  const noEmpty = scratchNoEmpty;
  noFill[0] = 0;
  noEmpty[0] = 0;
  for (let i = 0; i < n; i++) {
    noFill[i + 1] = noFill[i]! + (cells[i] === 0 ? 1 : 0);
    noEmpty[i + 1] = noEmpty[i]! + (cells[i] === 1 ? 1 : 0);
  }
}

// ---------------------------------------------------------------------------
// Exact line solver.
//
// pref[p * stride + j] is true when the first j blocks of the clue can be
// placed inside cells [0, p). suff[q * stride + j] is true when blocks j..k-1
// can be placed inside cells [q, n). A cell can be empty when some split j of
// the blocks fits on either side of it; it can be filled when some block can
// cover it with valid placements on both sides. Cells that can only be one
// way are forced; a line with no placement at all is a contradiction.
// ---------------------------------------------------------------------------

export function solveLine(
  clue: number[],
  cells: Int8Array,
  n: number,
  out: Int8Array,
): boolean {
  const k = clue.length;
  const stride = k + 1;
  ensureScratch((n + 1) * stride, n + 1);
  const pref = scratchPref;
  const suff = scratchSuff;
  fillPrefixSums(cells, n);
  const noFill = scratchNoFill;
  const canFillRange = (a: number, b: number): boolean =>
    noFill[b]! - noFill[a]! === 0;

  // Forward table.
  pref[0] = 1;
  for (let p = 1; p <= n; p++) {
    pref[p * stride] = cells[p - 1] !== 1 && pref[(p - 1) * stride] === 1 ? 1 : 0;
  }
  for (let j = 1; j <= k; j++) pref[j] = 0;
  for (let p = 1; p <= n; p++) {
    for (let j = 1; j <= k; j++) {
      let ok = 0;
      if (cells[p - 1] !== 1 && pref[(p - 1) * stride + j] === 1) ok = 1;
      const c = clue[j - 1]!;
      if (ok === 0 && c <= p && canFillRange(p - c, p)) {
        if (p - c === 0) {
          if (j === 1) ok = 1;
        } else if (
          cells[p - c - 1] !== 1 &&
          pref[(p - c - 1) * stride + (j - 1)] === 1
        ) {
          ok = 1;
        }
      }
      pref[p * stride + j] = ok;
    }
  }

  // Backward table.
  suff[n * stride + k] = 1;
  for (let j = 0; j < k; j++) suff[n * stride + j] = 0;
  for (let q = n - 1; q >= 0; q--) {
    suff[q * stride + k] =
      cells[q] !== 1 && suff[(q + 1) * stride + k] === 1 ? 1 : 0;
  }
  for (let q = n - 1; q >= 0; q--) {
    for (let j = k - 1; j >= 0; j--) {
      let ok = 0;
      if (cells[q] !== 1 && suff[(q + 1) * stride + j] === 1) ok = 1;
      const c = clue[j]!;
      if (ok === 0 && q + c <= n && canFillRange(q, q + c)) {
        if (q + c === n) {
          if (j === k - 1) ok = 1;
        } else if (
          cells[q + c] !== 1 &&
          suff[(q + c + 1) * stride + (j + 1)] === 1
        ) {
          ok = 1;
        }
      }
      suff[q * stride + j] = ok;
    }
  }

  if (pref[n * stride + k] !== 1) return false;

  // Forced cells.
  const fillable = scratchFillable;
  for (let p = 0; p < n; p++) fillable[p] = 0;
  for (let j = 0; j < k; j++) {
    const c = clue[j]!;
    for (let s = 0; s + c <= n; s++) {
      const left =
        s === 0 ? j === 0 : cells[s - 1] !== 1 && pref[(s - 1) * stride + j] === 1;
      if (!left) continue;
      const right =
        s + c === n
          ? j === k - 1
          : cells[s + c] !== 1 && suff[(s + c + 1) * stride + (j + 1)] === 1;
      if (!right) continue;
      if (!canFillRange(s, s + c)) continue;
      for (let p = s; p < s + c; p++) fillable[p] = 1;
    }
  }
  for (let p = 0; p < n; p++) {
    let emptyable = 0;
    if (cells[p] !== 1) {
      for (let j = 0; j <= k; j++) {
        if (pref[p * stride + j] === 1 && suff[(p + 1) * stride + j] === 1) {
          emptyable = 1;
          break;
        }
      }
    }
    const f = fillable[p] === 1;
    if (f && emptyable === 0) out[p] = 1;
    else if (!f && emptyable === 1) out[p] = 0;
    else out[p] = -1;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Placement counting: same recurrences as the line solver, but counting
// placements (capped) instead of booleans. Returns the total number of
// placements consistent with the known cells (capped at COUNT_CAP) and
// fills fillCount[p] with the number of those placements where cell p is
// filled. A cell's share fillCount[p] / total is its fill probability over
// the line's placements.
// ---------------------------------------------------------------------------

function lineCounts(
  clue: number[],
  cells: Int8Array,
  n: number,
): number {
  const k = clue.length;
  const stride = k + 1;
  ensureScratch((n + 1) * stride, n + 1);
  const fwd = scratchCountFwd;
  const bwd = scratchCountBwd;
  const fillCount = scratchFillCount;
  fillPrefixSums(cells, n);
  const noFill = scratchNoFill;
  const canFillRange = (a: number, b: number): boolean =>
    noFill[b]! - noFill[a]! === 0;
  const cap = (x: number): number => (x > COUNT_CAP ? COUNT_CAP : x);

  fwd[0] = 1;
  for (let j = 1; j <= k; j++) fwd[j] = 0;
  for (let p = 1; p <= n; p++) {
    fwd[p * stride] = cells[p - 1] !== 1 ? fwd[(p - 1) * stride]! : 0;
  }
  for (let p = 1; p <= n; p++) {
    for (let j = 1; j <= k; j++) {
      let ways = cells[p - 1] !== 1 ? fwd[(p - 1) * stride + j]! : 0;
      const c = clue[j - 1]!;
      if (c <= p && canFillRange(p - c, p)) {
        if (p - c === 0) {
          if (j === 1) ways += 1;
        } else if (cells[p - c - 1] !== 1) {
          ways += fwd[(p - c - 1) * stride + (j - 1)]!;
        }
      }
      fwd[p * stride + j] = cap(ways);
    }
  }

  bwd[n * stride + k] = 1;
  for (let j = 0; j < k; j++) bwd[n * stride + j] = 0;
  for (let q = n - 1; q >= 0; q--) {
    bwd[q * stride + k] = cells[q] !== 1 ? bwd[(q + 1) * stride + k]! : 0;
  }
  for (let q = n - 1; q >= 0; q--) {
    for (let j = k - 1; j >= 0; j--) {
      let ways = cells[q] !== 1 ? bwd[(q + 1) * stride + j]! : 0;
      const c = clue[j]!;
      if (q + c <= n && canFillRange(q, q + c)) {
        if (q + c === n) {
          if (j === k - 1) ways += 1;
        } else if (cells[q + c] !== 1) {
          ways += bwd[(q + c + 1) * stride + (j + 1)]!;
        }
      }
      bwd[q * stride + j] = cap(ways);
    }
  }

  const total = fwd[n * stride + k]!;
  for (let p = 0; p < n; p++) fillCount[p] = 0;
  if (total > 0) {
    for (let j = 0; j < k; j++) {
      const c = clue[j]!;
      for (let s = 0; s + c <= n; s++) {
        if (!canFillRange(s, s + c)) continue;
        const left =
          s === 0 ? (j === 0 ? 1 : 0) : cells[s - 1] !== 1 ? fwd[(s - 1) * stride + j]! : 0;
        if (left === 0) continue;
        const right =
          s + c === n
            ? j === k - 1
              ? 1
              : 0
            : cells[s + c] !== 1
              ? bwd[(s + c + 1) * stride + (j + 1)]!
              : 0;
        if (right === 0) continue;
        const ways = cap(left * right);
        for (let p = s; p < s + c; p++) {
          fillCount[p] = cap(fillCount[p]! + ways);
        }
      }
    }
  }
  return total;
}

// Enumerates every placement of a line's clue consistent with its known
// cells, up to `cap` placements, each as an Int8Array of 0/1 of length n.
function enumeratePlacements(
  clue: number[],
  cells: Int8Array,
  n: number,
  cap: number,
): Int8Array[] {
  const out: Int8Array[] = [];
  const cur = new Int8Array(n);
  const rec = (b: number, pos: number): void => {
    if (out.length >= cap) return;
    if (b === clue.length) {
      for (let i = pos; i < n; i++) if (cells[i] === 1) return;
      out.push(cur.slice());
      return;
    }
    const c = clue[b]!;
    let rest = 0;
    for (let j = b + 1; j < clue.length; j++) rest += clue[j]! + 1;
    for (let s = pos; s + c + rest <= n; s++) {
      let ok = true;
      if (s > 0 && cells[s - 1] === 1) ok = false;
      for (let i = pos; i < s && ok; i++) if (cells[i] === 1) ok = false;
      for (let i = 0; i < c && ok; i++) if (cells[s + i] === 0) ok = false;
      if (!ok) continue;
      for (let i = 0; i < c; i++) cur[s + i] = 1;
      rec(b + 1, s + c + 1);
      for (let i = 0; i < c; i++) cur[s + i] = 0;
      if (out.length >= cap) return;
    }
  };
  rec(0, 0);
  return out;
}

// ---------------------------------------------------------------------------
// Propagation: run lines to a fixed point. `changed` lists the cell indexes
// that changed since the parent's fixed point (null = every line, for the
// first run); only lines touching a changed cell can move, so a search
// branch re-solves a handful of lines instead of the whole grid.
// Returns false on contradiction.
// ---------------------------------------------------------------------------

interface SolverState {
  puzzle: Puzzle;
  grid: Int8Array;
  lineBuf: Int8Array;
  forced: Int8Array;
  work: number;
  aborted: boolean;
  probeDone: boolean;
  bestGrid: Int8Array | null;
}

function propagate(st: SolverState, changed: Int32Array | null): boolean {
  const { puzzle, grid } = st;
  const { w, h } = puzzle;
  const rowDirty = new Uint8Array(h);
  const colDirty = new Uint8Array(w);
  const queue: number[] = [];
  if (changed === null) {
    rowDirty.fill(1);
    colDirty.fill(1);
    for (let r = 0; r < h; r++) queue.push(r);
    for (let c = 0; c < w; c++) queue.push(h + c);
  } else {
    for (let i = 0; i < changed.length; i++) {
      const idx = changed[i]!;
      const r = Math.floor(idx / w);
      const c = idx % w;
      if (rowDirty[r] === 0) {
        rowDirty[r] = 1;
        queue.push(r);
      }
      if (colDirty[c] === 0) {
        colDirty[c] = 1;
        queue.push(h + c);
      }
    }
  }
  let head = 0;
  while (head < queue.length) {
    const id = queue[head++]!;
    if (id < h) {
      const r = id;
      if (rowDirty[r] === 0) continue;
      rowDirty[r] = 0;
      for (let c = 0; c < w; c++) st.lineBuf[c] = grid[r * w + c]!;
      st.work++;
      if (!solveLine(puzzle.rows[r]!, st.lineBuf, w, st.forced)) return false;
      for (let c = 0; c < w; c++) {
        const f = st.forced[c]!;
        if (f !== -1 && grid[r * w + c] === -1) {
          grid[r * w + c] = f;
          if (colDirty[c] === 0) {
            colDirty[c] = 1;
            queue.push(h + c);
          }
        }
      }
    } else {
      const c = id - h;
      if (colDirty[c] === 0) continue;
      colDirty[c] = 0;
      for (let r = 0; r < h; r++) st.lineBuf[r] = grid[r * w + c]!;
      st.work++;
      if (!solveLine(puzzle.cols[c]!, st.lineBuf, h, st.forced)) return false;
      for (let r = 0; r < h; r++) {
        const f = st.forced[r]!;
        if (f !== -1 && grid[r * w + c] === -1) {
          grid[r * w + c] = f;
          if (rowDirty[r] === 0) {
            rowDirty[r] = 1;
            queue.push(r);
          }
        }
      }
    }
  }
  return true;
}

// ---------------------------------------------------------------------------
// Strong probing: for each unknown cell, try both values with propagation
// and keep what the two trials agree on. A value that contradicts is ruled
// out and the whole other trial's grid is adopted (it is already at a fixed
// point); when both trials stay consistent, every cell they both forced to
// the same value is fixed too. One pass scans every unknown cell; the caller
// repeats passes until one forces nothing. Returns 1 when it forced at
// least one cell, 0 when nothing moved, -1 on contradiction, 2 when the
// probe budget ran out (stop probing, keep the grid as it stands). The
// both-trials-agree step is what makes this far stronger than ruling out a
// single value: on the medium puzzles it settles nearly the whole grid, and
// it is what lets the search finish a puzzle probing alone cannot.
// ---------------------------------------------------------------------------

function probeStrong(st: SolverState): number {
  const { puzzle, grid } = st;
  const { w, h } = puzzle;
  const changedOne = new Int32Array(1);
  const changedMany = new Int32Array(w * h);
  let forcedAny = false;
  for (let idx = 0; idx < w * h; idx++) {
    if (grid[idx] !== -1) continue;
    if (st.work > PROBE_STRONG_WORK_CAP) return 2;
    const a = grid.slice();
    a[idx] = 1;
    st.grid = a;
    changedOne[0] = idx;
    const okA = propagate(st, changedOne);
    st.grid = grid;
    if (st.work > PROBE_STRONG_WORK_CAP) return 2;
    const b = grid.slice();
    b[idx] = 0;
    st.grid = b;
    const okB = propagate(st, changedOne);
    st.grid = grid;
    if (st.work > PROBE_STRONG_WORK_CAP) return 2;
    if (!okA && !okB) return -1;
    if (!okA) {
      // Filling contradicts, so the cell is empty: adopt the whole
      // empty-trial grid, which propagation already settled.
      grid.set(b);
      forcedAny = true;
      continue;
    }
    if (!okB) {
      grid.set(a);
      forcedAny = true;
      continue;
    }
    // Both trials stay consistent: fix the cells they both forced alike.
    let count = 0;
    for (let i = 0; i < w * h; i++) {
      if (grid[i] === -1 && a[i] !== -1 && a[i] === b[i]) {
        grid[i] = a[i];
        changedMany[count++] = i;
      }
    }
    if (count > 0) {
      forcedAny = true;
      st.grid = grid;
      if (!propagate(st, changedMany.subarray(0, count))) return -1;
      if (st.work > PROBE_STRONG_WORK_CAP) return 2;
    }
  }
  return forcedAny ? 1 : 0;
}

// ---------------------------------------------------------------------------
// Search. The branch line is the one with the fewest unknown cells. When it
// has few consistent placements, each placement is tried in turn (a placement
// fixes the whole line at once). Otherwise the unknown cell whose placement
// share is closest to even is branched on, likelier value first. The solved
// state is copied back up into each level's grid on success, so the caller
// never keeps a stale partial grid.
// ---------------------------------------------------------------------------

interface BranchLine {
  isRow: boolean;
  index: number;
  unknown: number;
}

function pickBranchLine(puzzle: Puzzle, grid: Int8Array): BranchLine | null {
  const { w, h } = puzzle;
  let best: BranchLine | null = null;
  for (let r = 0; r < h; r++) {
    let count = 0;
    for (let c = 0; c < w; c++) if (grid[r * w + c] === -1) count++;
    if (count > 0 && (best === null || count < best.unknown)) {
      best = { isRow: true, index: r, unknown: count };
      if (count === 1) return best;
    }
  }
  for (let c = 0; c < w; c++) {
    let count = 0;
    for (let r = 0; r < h; r++) if (grid[r * w + c] === -1) count++;
    if (count > 0 && (best === null || count < best.unknown)) {
      best = { isRow: false, index: c, unknown: count };
      if (count === 1) return best;
    }
  }
  return best;
}

function extractLine(
  st: SolverState,
  line: BranchLine,
): { clue: number[]; n: number } {
  const { puzzle, grid } = st;
  const { w, h } = puzzle;
  if (line.isRow) {
    const r = line.index;
    for (let c = 0; c < w; c++) st.lineBuf[c] = grid[r * w + c]!;
    return { clue: puzzle.rows[r]!, n: w };
  }
  const c = line.index;
  for (let r = 0; r < h; r++) st.lineBuf[r] = grid[r * w + c]!;
  return { clue: puzzle.cols[c]!, n: h };
}

function applyLine(
  grid: Int8Array,
  puzzle: Puzzle,
  line: BranchLine,
  placement: Int8Array,
  changed: Int32Array,
): number {
  const { w } = puzzle;
  let count = 0;
  if (line.isRow) {
    const r = line.index;
    for (let c = 0; c < w; c++) {
      const idx = r * w + c;
      if (grid[idx] === -1) {
        grid[idx] = placement[c]!;
        changed[count++] = idx;
      }
    }
  } else {
    const c = line.index;
    for (let r = 0; r < puzzle.h; r++) {
      const idx = r * w + c;
      if (grid[idx] === -1) {
        grid[idx] = placement[r]!;
        changed[count++] = idx;
      }
    }
  }
  return count;
}

function search(st: SolverState, grid: Int8Array): boolean {
  const line = pickBranchLine(st.puzzle, grid);
  if (line === null) return true;
  const { clue, n } = extractLine(st, line);
  const total = lineCounts(clue, st.lineBuf, n);
  const fillCount = scratchFillCount;
  const { w } = st.puzzle;

  if (total > 0 && total <= PLACEMENT_BRANCH_MAX) {
    const placements = enumeratePlacements(clue, st.lineBuf, n, PLACEMENT_BRANCH_MAX + 1);
    const changed = new Int32Array(n);
    for (const placement of placements) {
      if (st.aborted) return false;
      const child = grid.slice();
      const count = applyLine(child, st.puzzle, line, placement, changed);
      st.grid = child;
      const ok = propagate(st, changed.subarray(0, count));
      if (st.work > SEARCH_WORK_CAP) st.aborted = true;
      if (ok && !st.aborted && search(st, child)) {
        grid.set(child);
        return true;
      }
      st.grid = grid;
      if (st.aborted) return false;
    }
    return false;
  }

  // Balanced-cell branch: the unknown cell whose placement share is closest
  // to even splits the line's placements best; try its likelier value first.
  let bestPos = -1;
  let bestScore = Number.MAX_SAFE_INTEGER;
  let bestFrac = 0.5;
  if (line.isRow) {
    const r = line.index;
    for (let c = 0; c < w; c++) {
      const idx = r * w + c;
      if (grid[idx] !== -1) continue;
      const frac = total > 0 ? fillCount[c]! / total : 0.5;
      const score = Math.abs(frac - 0.5);
      if (score < bestScore) {
        bestScore = score;
        bestPos = idx;
        bestFrac = frac;
      }
    }
  } else {
    const c = line.index;
    for (let r = 0; r < st.puzzle.h; r++) {
      const idx = r * w + c;
      if (grid[idx] !== -1) continue;
      const frac = total > 0 ? fillCount[r]! / total : 0.5;
      const score = Math.abs(frac - 0.5);
      if (score < bestScore) {
        bestScore = score;
        bestPos = idx;
        bestFrac = frac;
      }
    }
  }
  if (bestPos === -1) return true;
  // Try the likelier value by placement share first.
  const order = bestFrac >= 0.5 ? [1, 0] : [0, 1];
  const changed = new Int32Array(1);
  changed[0] = bestPos;
  for (const value of order) {
    if (st.aborted) return false;
    const child = grid.slice();
    child[bestPos] = value;
    st.grid = child;
    const ok = propagate(st, changed);
    if (st.work > SEARCH_WORK_CAP) st.aborted = true;
    if (ok && !st.aborted && search(st, child)) {
      grid.set(child);
      return true;
    }
    st.grid = grid;
    if (st.aborted) return false;
  }
  return false;
}

// ---------------------------------------------------------------------------
// Coordinate descent (local search) for puzzles propagation cannot move.
//
// Cost of a complete grid = the flips needed to satisfy every row plus the
// flips needed to satisfy every column. One step re-optimises a single line:
// for each cell, the cost of it being 0 or 1 is the perpendicular line's
// min-flips with that cell fixed, and a DP over the line picks the placement
// minimising the sum, driving that line's own cost term to 0. Sweeps
// alternate rows and columns until the cost is 0 (solved) or a sweep improves
// nothing (local minimum), then a new attempt restarts from fresh random
// placements. All randomness comes from a fixed-seed generator, so the run
// is deterministic.
// ---------------------------------------------------------------------------

const LOCAL_ROW_OPT_CAP = 3000;
const LOCAL_ATTEMPTS = 2;
const LOCAL_MAX_SWEEPS = 15;
const LOCAL_MAX_KICKS = 4;

let scratchMinFlips = new Int32Array(0);
let scratchMinFlipsNeed = 0;
let scratchRowDp = new Int32Array(0);
let scratchRowDpNeed = 0;

function ensureLocalScratch(need: number): void {
  if (scratchMinFlipsNeed < need) {
    scratchMinFlips = new Int32Array(need);
    scratchMinFlipsNeed = need;
  }
  if (scratchRowDpNeed < need) {
    scratchRowDp = new Int32Array(need);
    scratchRowDpNeed = need;
  }
}

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Per-cell fixed-value costs for one line: out0[p] (out1[p]) is the minimum
// flips to satisfy the line's clue with cell p fixed to 0 (to 1), the other
// cells free to match `cells` as closely as possible. Forward and backward
// min-plus tables give every cell's cost in O(n*k).
function lineFixedCosts(
  cells: Int8Array,
  clue: number[],
  n: number,
  out0: Int32Array,
  out1: Int32Array,
): void {
  const k = clue.length;
  const stride = k + 1;
  ensureScratch((n + 1) * stride, n + 1);
  ensureLocalScratch((n + 1) * stride);
  const fwd = scratchMinFlips;
  const bwd = scratchRowDp;
  const prefZero = scratchNoFill;
  prefZero[0] = 0;
  for (let i = 0; i < n; i++) prefZero[i + 1] = prefZero[i]! + (cells[i] === 0 ? 1 : 0);
  const INF = 1000000;
  fwd[0] = 0;
  for (let j = 1; j <= k; j++) fwd[j] = INF;
  for (let i = 1; i <= n; i++) {
    fwd[i * stride] = fwd[(i - 1) * stride]! + (cells[i - 1] === 1 ? 1 : 0);
  }
  for (let i = 1; i <= n; i++) {
    for (let j = 1; j <= k; j++) {
      let best = fwd[(i - 1) * stride + j]! + (cells[i - 1] === 1 ? 1 : 0);
      const c = clue[j - 1]!;
      if (c <= i) {
        const blockFlips = prefZero[i]! - prefZero[i - c]!;
        const sepFlips = i - c > 0 && cells[i - c - 1] === 1 ? 1 : 0;
        const base =
          i - c === 0 ? (j === 1 ? 0 : INF) : fwd[(i - c - 1) * stride + (j - 1)]!;
        const cand = base + blockFlips + sepFlips;
        if (cand < best) best = cand;
      }
      fwd[i * stride + j] = best;
    }
  }
  bwd[n * stride + k] = 0;
  for (let j = 0; j < k; j++) bwd[n * stride + j] = INF;
  for (let i = n - 1; i >= 0; i--) {
    bwd[i * stride + k] = bwd[(i + 1) * stride + k]! + (cells[i] === 1 ? 1 : 0);
  }
  for (let i = n - 1; i >= 0; i--) {
    for (let j = k - 1; j >= 0; j--) {
      let best = bwd[(i + 1) * stride + j]! + (cells[i] === 1 ? 1 : 0);
      const c = clue[j]!;
      if (i + c <= n) {
        const blockFlips = prefZero[i + c]! - prefZero[i]!;
        const sepFlips = i + c < n && cells[i + c] === 1 ? 1 : 0;
        const base =
          i + c === n ? (j === k - 1 ? 0 : INF) : bwd[(i + c + 1) * stride + (j + 1)]!;
        const cand = base + blockFlips + sepFlips;
        if (cand < best) best = cand;
      }
      bwd[i * stride + j] = best;
    }
  }
  for (let p = 0; p < n; p++) {
    let best0 = INF;
    for (let j = 0; j <= k; j++) {
      const cand =
        fwd[p * stride + j]! + (cells[p] === 1 ? 1 : 0) + bwd[(p + 1) * stride + j]!;
      if (cand < best0) best0 = cand;
    }
    out0[p] = best0;
    let best1 = INF;
    for (let j = 0; j < k; j++) {
      const c = clue[j]!;
      const sMin = Math.max(0, p - c + 1);
      const sMax = Math.min(p, n - c);
      for (let s = sMin; s <= sMax; s++) {
        const blockFlips = prefZero[s + c]! - prefZero[s]!;
        const sepFlips = s + c < n && cells[s + c] === 1 ? 1 : 0;
        // The first j blocks sit in [0, s) with cell s-1 empty (the
        // separator before this block); fwd[s][j] alone does not promise
        // that, so cost it as fwd[s-1][j] plus the separator's flip.
        const before =
          s === 0
            ? j === 0
              ? 0
              : INF
            : fwd[(s - 1) * stride + j]! + (cells[s - 1] === 1 ? 1 : 0);
        const after =
          s + c === n
            ? j === k - 1
              ? 0
              : INF
            : bwd[(s + c + 1) * stride + (j + 1)]!;
        const cand = before + blockFlips + sepFlips + after;
        if (cand < best1) best1 = cand;
      }
    }
    out1[p] = best1;
  }
}

// Minimum flips to make `target` (0/1 of length n) satisfy `clue`.
// Forward min-plus DP over the same recurrences as the line solver.
function minFlipsLine(target: Int8Array, clue: number[], n: number): number {
  const k = clue.length;
  const stride = k + 1;
  ensureScratch((n + 1) * stride, n + 1);
  ensureLocalScratch((n + 1) * stride);
  const g = scratchMinFlips;
  const INF = 1000000;
  const prefZero = scratchNoFill;
  prefZero[0] = 0;
  for (let i = 0; i < n; i++) prefZero[i + 1] = prefZero[i]! + (target[i] === 0 ? 1 : 0);
  for (let j = 0; j <= k; j++) g[j] = j === 0 ? 0 : INF;
  for (let i = 1; i <= n; i++) {
    g[i * stride] = g[(i - 1) * stride]! + (target[i - 1] === 1 ? 1 : 0);
  }
  for (let i = 1; i <= n; i++) {
    for (let j = 1; j <= k; j++) {
      let best = g[(i - 1) * stride + j]! + (target[i - 1] === 1 ? 1 : 0);
      const c = clue[j - 1]!;
      if (c <= i) {
        const blockFlips = prefZero[i]! - prefZero[i - c]!;
        const sepFlips = i - c > 0 && target[i - c - 1] === 1 ? 1 : 0;
        const base =
          i - c === 0 ? (j === 1 ? 0 : INF) : g[(i - c - 1) * stride + (j - 1)]!;
        const cand = base + blockFlips + sepFlips;
        if (cand < best) best = cand;
      }
      g[i * stride + j] = best;
    }
  }
  return g[n * stride + k]!;
}

// Picks the placement of `clue` over n cells minimising the sum of the
// per-cell costs cost0/cost1, writing 0/1 into `out` and returning the min
// cost. A cell cost of INF forbids that value (a fixed cell from propagation).
function rowBestPlacement(
  cost0: Int32Array,
  cost1: Int32Array,
  clue: number[],
  n: number,
  out: Int8Array,
): number {
  const k = clue.length;
  const stride = k + 1;
  ensureScratch((n + 1) * stride, n + 1);
  ensureLocalScratch((n + 1) * stride);
  const h = scratchRowDp;
  const INF = 1000000;
  const prefCost1 = scratchNoEmpty;
  prefCost1[0] = 0;
  for (let i = 0; i < n; i++) prefCost1[i + 1] = prefCost1[i]! + cost1[i]!;
  for (let j = 0; j <= k; j++) h[j] = j === 0 ? 0 : INF;
  for (let i = 1; i <= n; i++) {
    h[i * stride] = h[(i - 1) * stride]! + cost0[i - 1]!;
  }
  for (let i = 1; i <= n; i++) {
    for (let j = 1; j <= k; j++) {
      let best = h[(i - 1) * stride + j]! + cost0[i - 1]!;
      const c = clue[j - 1]!;
      if (c <= i) {
        const blockCost = prefCost1[i]! - prefCost1[i - c]!;
        const sepCost = i - c > 0 ? cost0[i - c - 1]! : 0;
        const base =
          i - c === 0 ? (j === 1 ? 0 : INF) : h[(i - c - 1) * stride + (j - 1)]!;
        const cand = base + blockCost + sepCost;
        if (cand < best) best = cand;
      }
      h[i * stride + j] = best;
    }
  }
  const total = h[n * stride + k]!;
  for (let i = 0; i < n; i++) out[i] = 0;
  let i = n;
  let j = k;
  while (j > 0 && i > 0) {
    const c = clue[j - 1]!;
    const emptyCost = h[(i - 1) * stride + j]! + cost0[i - 1]!;
    if (h[i * stride + j] === emptyCost) {
      out[i - 1] = 0;
      i--;
    } else {
      for (let p = i - c; p < i; p++) out[p] = 1;
      if (i - c > 0) out[i - c - 1] = 0;
      i = i - c - 1;
      j--;
      if (i < 0) i = 0;
    }
  }
  return total;
}

function localSearch(st: SolverState): boolean {
  const { puzzle } = st;
  const { w, h } = puzzle;
  const fixed = st.grid;
  const grid = new Int8Array(w * h);
  const colTarget = new Int8Array(h);
  const rowTarget = new Int8Array(w);
  const maxSide = Math.max(w, h);
  const cost0 = new Int32Array(maxSide);
  const cost1 = new Int32Array(maxSide);
  const rowOut = new Int8Array(w);
  const colOut = new Int8Array(h);
  const order = new Int32Array(maxSide);
  // Per-line fixed-value cost tables, recomputed once per sweep phase:
  // colCost0[c*h+r] is column c's cost with cell (r,c) fixed to 0, and
  // rowCost0[r*w+c] is row r's cost with cell (r,c) fixed to 0 (cost1 likewise).
  // A sweep's line optimisations read these tables, so one sweep costs a few
  // DP passes per line instead of one per line per cell.
  const colCost0 = new Int32Array(w * h);
  const colCost1 = new Int32Array(w * h);
  const rowCost0 = new Int32Array(h * w);
  const rowCost1 = new Int32Array(h * w);
  const tmp0 = new Int32Array(maxSide);
  const tmp1 = new Int32Array(maxSide);
  const lineBuf = new Int8Array(maxSide);
  let rowOpts = 0;

  const computeColCosts = (): void => {
    for (let c = 0; c < w; c++) {
      for (let r = 0; r < h; r++) lineBuf[r] = grid[r * w + c]!;
      lineFixedCosts(lineBuf, puzzle.cols[c]!, h, tmp0, tmp1);
      for (let r = 0; r < h; r++) {
        colCost0[c * h + r] = tmp0[r]!;
        colCost1[c * h + r] = tmp1[r]!;
      }
    }
  };
  const computeRowCosts = (): void => {
    for (let r = 0; r < h; r++) {
      for (let c = 0; c < w; c++) lineBuf[c] = grid[r * w + c]!;
      lineFixedCosts(lineBuf, puzzle.rows[r]!, w, tmp0, tmp1);
      for (let c = 0; c < w; c++) {
        rowCost0[r * w + c] = tmp0[c]!;
        rowCost1[r * w + c] = tmp1[c]!;
      }
    }
  };

  // Symmetric cost: flips to satisfy every row plus flips to satisfy every
  // column. A line optimisation drives its own term to 0, so the alternating
  // sweeps descend on this one number.
  const totalCost = (): number => {
    let sum = 0;
    for (let c = 0; c < w; c++) {
      for (let rr = 0; rr < h; rr++) colTarget[rr] = grid[rr * w + c]!;
      sum += minFlipsLine(colTarget, puzzle.cols[c]!, h);
    }
    for (let r = 0; r < h; r++) {
      for (let cc = 0; cc < w; cc++) rowTarget[cc] = grid[r * w + cc]!;
      sum += minFlipsLine(rowTarget, puzzle.rows[r]!, w);
    }
    return sum;
  };

  // Re-optimises one line against the perpendicular lines' cost tables.
  const optimiseLine = (isRow: boolean, idx: number): void => {
    if (isRow) {
      for (let c = 0; c < w; c++) {
        const f = fixed[idx * w + c]!;
        if (f === 1) {
          cost0[c] = 1000000;
          cost1[c] = 0;
        } else if (f === 0) {
          cost0[c] = 0;
          cost1[c] = 1000000;
        } else {
          cost0[c] = colCost0[c * h + idx]!;
          cost1[c] = colCost1[c * h + idx]!;
        }
      }
      rowOpts++;
      rowBestPlacement(cost0, cost1, puzzle.rows[idx]!, w, rowOut);
      for (let c = 0; c < w; c++) grid[idx * w + c] = rowOut[c]!;
    } else {
      for (let r = 0; r < h; r++) {
        const f = fixed[r * w + idx]!;
        if (f === 1) {
          cost0[r] = 1000000;
          cost1[r] = 0;
        } else if (f === 0) {
          cost0[r] = 0;
          cost1[r] = 1000000;
        } else {
          cost0[r] = rowCost0[r * w + idx]!;
          cost1[r] = rowCost1[r * w + idx]!;
        }
      }
      rowOpts++;
      rowBestPlacement(cost0, cost1, puzzle.cols[idx]!, h, colOut);
      for (let r = 0; r < h; r++) grid[r * w + idx] = colOut[r]!;
    }
  };

  // One full alternating sweep: rows against fresh column tables, then
  // columns against fresh row tables.
  const sweep = (rng: () => number): void => {
    computeColCosts();
    for (let i = 0; i < h; i++) order[i] = i;
    for (let i = h - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      const t = order[i]!;
      order[i] = order[j]!;
      order[j] = t;
    }
    for (let oi = 0; oi < h; oi++) {
      if (rowOpts > LOCAL_ROW_OPT_CAP) return;
      optimiseLine(true, order[oi]!);
    }
    computeRowCosts();
    for (let i = 0; i < w; i++) order[i] = i;
    for (let i = w - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      const t = order[i]!;
      order[i] = order[j]!;
      order[j] = t;
    }
    for (let oi = 0; oi < w; oi++) {
      if (rowOpts > LOCAL_ROW_OPT_CAP) return;
      optimiseLine(false, order[oi]!);
    }
  };

  // A random placement for one row, respecting the cells propagation fixed.
  const randomRow = (r: number, rng: () => number): void => {
    for (let c = 0; c < w; c++) {
      const f = fixed[r * w + c]!;
      if (f === 1) {
        cost0[c] = 1000000;
        cost1[c] = 0;
      } else if (f === 0) {
        cost0[c] = 0;
        cost1[c] = 1000000;
      } else {
        cost0[c] = Math.floor(rng() * 10);
        cost1[c] = Math.floor(rng() * 10);
      }
    }
    rowBestPlacement(cost0, cost1, puzzle.rows[r]!, w, rowOut);
    for (let c = 0; c < w; c++) grid[r * w + c] = rowOut[c]!;
  };

  let bestCost = Number.MAX_SAFE_INTEGER;
  let best: Int8Array | null = null;

  for (let attempt = 0; attempt < LOCAL_ATTEMPTS; attempt++) {
    if (rowOpts > LOCAL_ROW_OPT_CAP) break;
    const rng = mulberry32(
      0x9e3779b9 ^ (w * 7919 + h * 104729 + attempt * 2654435761),
    );
    for (let r = 0; r < h; r++) randomRow(r, rng);
    let cost = totalCost();
    if (cost < bestCost) {
      bestCost = cost;
      best = grid.slice();
    }
    if (cost === 0) {
      st.grid = grid;
      st.bestGrid = grid;
      return true;
    }
    // Iterated local search: descend to a minimum, kick the best grid by
    // re-randomising a few rows, and descend again.
    for (let kick = 0; kick <= LOCAL_MAX_KICKS; kick++) {
      if (rowOpts > LOCAL_ROW_OPT_CAP) break;
      let stalled = false;
      for (let s = 0; s < LOCAL_MAX_SWEEPS && !stalled; s++) {
        if (rowOpts > LOCAL_ROW_OPT_CAP) break;
        sweep(rng);
        const newCost = totalCost();
        if (newCost === 0) {
          st.grid = grid;
          st.bestGrid = grid;
          return true;
        }
        if (newCost < bestCost) {
          bestCost = newCost;
          best = grid.slice();
        }
        if (newCost >= cost) stalled = true;
        cost = newCost;
      }
      if (rowOpts > LOCAL_ROW_OPT_CAP || kick === LOCAL_MAX_KICKS) break;
      grid.set(best!);
      const kickRows = 6 + Math.floor(rng() * 8);
      for (let i = 0; i < kickRows; i++) {
        randomRow(Math.floor(rng() * h), rng);
      }
      cost = totalCost();
    }
  }
  st.bestGrid = best;
  return false;
}

// ---------------------------------------------------------------------------
// Stochastic local search (simulated annealing) for the big puzzles, where
// propagation and probing leave thousands of cells unknown and exact search
// thrashes. Cost of a complete grid is the sum over every row and column of
// its run-alignment cost: the runs of the line are matched to the clue in
// order, each run charged for how far its length is from its clue, extra
// runs charged their length and missing blocks charged theirs. That cost is
// zero exactly when the grid satisfies every clue, and it is O(n) a line,
// so a flip's delta is two cheap evaluations. Moves are single targeted
// flips (a cell at a run boundary, an interior split of a too-long run, or
// a fill of the biggest empty gap), block shifts (a whole run one cell
// left or right, two flips that move a block without changing the filled
// count) and swaps (one filled cell and one empty cell in the same line,
// which keep the line's filled count). A move is proposed in a violated
// line, accepted when it does not raise the cost and otherwise with the
// annealing probability, and the temperature cools geometrically. Several
// restarts from fresh seeded grids run in turn and the best grid over all
// of them is kept. Fixed cells from propagation and probing are never
// flipped. All budgets are counted in flips and every seed is fixed, so
// the run is deterministic.
// ---------------------------------------------------------------------------

function annealRunCost(target: Int8Array, clue: number[], n: number): number {
  let cost = 0;
  let ri = 0;
  let i = 0;
  while (i < n) {
    if (target[i] === 1) {
      let j = i;
      while (j < n && target[j] === 1) j++;
      const len = j - i;
      if (ri < clue.length) cost += Math.abs(len - clue[ri]!);
      else cost += len;
      ri++;
      i = j;
    } else {
      i++;
    }
  }
  for (let j = ri; j < clue.length; j++) cost += clue[j]!;
  return cost;
}

// Candidate flips for one line: cells whose flip plausibly repairs it.
// Writes positions into cand and returns the count.
function annealCandidates(
  cells: Int8Array,
  clue: number[],
  n: number,
  cand: Int32Array,
): number {
  let count = 0;
  let ri = 0;
  let i = 0;
  while (i < n) {
    if (cells[i] === 1) {
      let j = i;
      while (j < n && cells[j] === 1) j++;
      const len = j - i;
      if (ri < clue.length) {
        const want = clue[ri]!;
        if (len < want) {
          if (i > 0) cand[count++] = i - 1;
          if (j < n) cand[count++] = j;
        } else if (len > want) {
          cand[count++] = i;
          cand[count++] = j - 1;
          if (len > 2) cand[count++] = (i + j) >> 1;
        } else if (ri + 1 < clue.length) {
          cand[count++] = (i + j) >> 1;
        }
      } else {
        cand[count++] = i;
        cand[count++] = j - 1;
        if (len > 2) cand[count++] = (i + j) >> 1;
      }
      ri++;
      i = j;
    } else {
      i++;
    }
  }
  if (ri < clue.length) {
    let bestGap = 0;
    let bestStart = -1;
    i = 0;
    while (i < n) {
      if (cells[i] === 0) {
        let j = i;
        while (j < n && cells[j] === 0) j++;
        if (j - i > bestGap) {
          bestGap = j - i;
          bestStart = i;
        }
        i = j;
      } else {
        i++;
      }
    }
    if (bestStart >= 0) cand[count++] = bestStart + (bestGap >> 1);
  }
  return count;
}

function annealBig(st: SolverState): boolean {
  const { puzzle } = st;
  const { w, h, rows, cols } = puzzle;
  const fixed = st.grid;
  const maxSide = Math.max(w, h);
  const lineBuf = new Int8Array(maxSide);
  const cand = new Int32Array(maxSide * 4 + 4);
  const rowBuf = new Int8Array(w);
  const colBuf = new Int8Array(h);
  let filled = 0;
  for (const r of rows) for (const b of r) filled += b;
  const dens = filled / (w * h);
  let bestTotal = Number.MAX_SAFE_INTEGER;
  let best: Int8Array | null = null;

  const recomputeRow = (grid: Int8Array, r: number): number => {
    for (let c = 0; c < w; c++) lineBuf[c] = grid[r * w + c]!;
    return annealRunCost(lineBuf, rows[r]!, w);
  };
  const recomputeCol = (grid: Int8Array, c: number): number => {
    for (let r = 0; r < h; r++) lineBuf[r] = grid[r * w + c]!;
    return annealRunCost(lineBuf, cols[c]!, h);
  };

  for (let attempt = 0; attempt < ANNEAL_ATTEMPTS; attempt++) {
    const rng = mulberry32(
      0x51ed2701 ^ (w * 1000003 + h * 9176 + attempt * 2654435761),
    );
    const grid = new Int8Array(w * h);
    for (let i = 0; i < w * h; i++) {
      grid[i] = fixed[i] !== -1 ? fixed[i]! : rng() < dens ? 1 : 0;
    }
    const rowCost = new Int32Array(h);
    const colCost = new Int32Array(w);
    let total = 0;
    for (let r = 0; r < h; r++) {
      rowCost[r] = recomputeRow(grid, r);
      total += rowCost[r]!;
    }
    for (let c = 0; c < w; c++) {
      colCost[c] = recomputeCol(grid, c);
      total += colCost[c]!;
    }
    const vRows: number[] = [];
    const vCols: number[] = [];
    const vRowPos = new Int32Array(h).fill(-1);
    const vColPos = new Int32Array(w).fill(-1);
    const addV = (arr: number[], pos: Int32Array, idx: number): void => {
      pos[idx] = arr.length;
      arr.push(idx);
    };
    const delV = (arr: number[], pos: Int32Array, idx: number): void => {
      const pi = pos[idx]!;
      const last = arr[arr.length - 1]!;
      arr[pi] = last;
      pos[last] = pi;
      arr.pop();
      pos[idx] = -1;
    };
    for (let r = 0; r < h; r++) if (rowCost[r]! > 0) addV(vRows, vRowPos, r);
    for (let c = 0; c < w; c++) if (colCost[c]! > 0) addV(vCols, vColPos, c);
    const setRow = (r: number, val: number): void => {
      const old = rowCost[r]!;
      rowCost[r] = val;
      total += val - old;
      if (old > 0 && val === 0) delV(vRows, vRowPos, r);
      else if (old === 0 && val > 0) addV(vRows, vRowPos, r);
    };
    const setCol = (c: number, val: number): void => {
      const old = colCost[c]!;
      colCost[c] = val;
      total += val - old;
      if (old > 0 && val === 0) delV(vCols, vColPos, c);
      else if (old === 0 && val > 0) addV(vCols, vColPos, c);
    };
    if (total < bestTotal) {
      bestTotal = total;
      best = grid.slice();
    }
    if (total === 0) {
      st.grid = grid;
      st.bestGrid = grid;
      return true;
    }
    const logT0 = Math.log(2.0);
    const logT1 = Math.log(0.02);
    for (let f = 0; f < ANNEAL_FLIPS_PER_ATTEMPT; f++) {
      const T = Math.exp(logT0 + ((logT1 - logT0) * f) / ANNEAL_FLIPS_PER_ATTEMPT);
      if (total === 0) {
        st.grid = grid;
        st.bestGrid = grid;
        return true;
      }
      const u = rng();
      if (u < 0.4 && (vRows.length > 0 || vCols.length > 0)) {
        // Swap: one filled and one empty cell in the same violated line.
        const isRow = vRows.length > 0 && (vCols.length === 0 || rng() < 0.5);
        if (isRow) {
          const r = vRows[(rng() * vRows.length) | 0]!;
          let c1 = -1;
          let c2 = -1;
          for (let t = 0; t < 8 && (c1 < 0 || c2 < 0); t++) {
            const c = (rng() * w) | 0;
            if (fixed[r * w + c] !== -1) continue;
            if (grid[r * w + c] === 1 && c1 < 0) c1 = c;
            if (grid[r * w + c] === 0 && c2 < 0) c2 = c;
          }
          if (c1 < 0 || c2 < 0) continue;
          const oldR = rowCost[r]!;
          const oldC1 = colCost[c1]!;
          const oldC2 = colCost[c2]!;
          grid[r * w + c1]! ^= 1;
          grid[r * w + c2]! ^= 1;
          const newR = recomputeRow(grid, r);
          const newC1 = recomputeCol(grid, c1);
          const newC2 = c2 === c1 ? oldC2 : recomputeCol(grid, c2);
          const delta = newR + newC1 + newC2 - (oldR + oldC1 + oldC2);
          if (delta <= 0 || rng() < Math.exp(-delta / T)) {
            setRow(r, newR);
            setCol(c1, newC1);
            if (c2 !== c1) setCol(c2, newC2);
            if (total < bestTotal) {
              bestTotal = total;
              best = grid.slice();
            }
          } else {
            grid[r * w + c1]! ^= 1;
            grid[r * w + c2]! ^= 1;
          }
        } else {
          const c = vCols[(rng() * vCols.length) | 0]!;
          let r1 = -1;
          let r2 = -1;
          for (let t = 0; t < 8 && (r1 < 0 || r2 < 0); t++) {
            const r = (rng() * h) | 0;
            if (fixed[r * w + c] !== -1) continue;
            if (grid[r * w + c] === 1 && r1 < 0) r1 = r;
            if (grid[r * w + c] === 0 && r2 < 0) r2 = r;
          }
          if (r1 < 0 || r2 < 0) continue;
          const oldC = colCost[c]!;
          const oldR1 = rowCost[r1]!;
          const oldR2 = rowCost[r2]!;
          grid[r1 * w + c]! ^= 1;
          grid[r2 * w + c]! ^= 1;
          const newC = recomputeCol(grid, c);
          const newR1 = recomputeRow(grid, r1);
          const newR2 = r2 === r1 ? oldR2 : recomputeRow(grid, r2);
          const delta = newC + newR1 + newR2 - (oldC + oldR1 + oldR2);
          if (delta <= 0 || rng() < Math.exp(-delta / T)) {
            setCol(c, newC);
            setRow(r1, newR1);
            if (r2 !== r1) setRow(r2, newR2);
            if (total < bestTotal) {
              bestTotal = total;
              best = grid.slice();
            }
          } else {
            grid[r1 * w + c]! ^= 1;
            grid[r2 * w + c]! ^= 1;
          }
        }
        continue;
      }
      if (u < 0.6 && (vRows.length > 0 || vCols.length > 0)) {
        // Block shift: one run of a violated line one cell left or right.
        const isRow = vRows.length > 0 && (vCols.length === 0 || rng() < 0.5);
        if (isRow) {
          const r = vRows[(rng() * vRows.length) | 0]!;
          for (let cc = 0; cc < w; cc++) lineBuf[cc] = grid[r * w + cc]!;
          const runs: number[][] = [];
          let i = 0;
          while (i < w) {
            if (lineBuf[i] === 1) {
              let j = i;
              while (j < w && lineBuf[j] === 1) j++;
              runs.push([i, j]);
              i = j;
            } else {
              i++;
            }
          }
          if (runs.length === 0) continue;
          const run = runs[(rng() * runs.length) | 0]!;
          const s = run[0]!;
          const e = run[1]!;
          const dir = rng() < 0.5 ? -1 : 1;
          let a = -1;
          let b = -1;
          if (dir === -1) {
            if (s === 0 || lineBuf[s - 1] === 1) continue;
            a = s - 1;
            b = e - 1;
          } else {
            if (e >= w || lineBuf[e] === 1) continue;
            a = s;
            b = e;
          }
          if (fixed[r * w + a] !== -1 || fixed[r * w + b] !== -1) continue;
          const oldR = rowCost[r]!;
          const oldCa = colCost[a]!;
          const oldCb = colCost[b]!;
          grid[r * w + a]! ^= 1;
          grid[r * w + b]! ^= 1;
          const newR = recomputeRow(grid, r);
          const newCa = recomputeCol(grid, a);
          const newCb = recomputeCol(grid, b);
          const delta = newR + newCa + newCb - (oldR + oldCa + oldCb);
          if (delta <= 0 || rng() < Math.exp(-delta / T)) {
            setRow(r, newR);
            setCol(a, newCa);
            setCol(b, newCb);
            if (total < bestTotal) {
              bestTotal = total;
              best = grid.slice();
            }
          } else {
            grid[r * w + a]! ^= 1;
            grid[r * w + b]! ^= 1;
          }
        } else {
          const c = vCols[(rng() * vCols.length) | 0]!;
          for (let rr = 0; rr < h; rr++) lineBuf[rr] = grid[rr * w + c]!;
          const runs: number[][] = [];
          let i = 0;
          while (i < h) {
            if (lineBuf[i] === 1) {
              let j = i;
              while (j < h && lineBuf[j] === 1) j++;
              runs.push([i, j]);
              i = j;
            } else {
              i++;
            }
          }
          if (runs.length === 0) continue;
          const run = runs[(rng() * runs.length) | 0]!;
          const s = run[0]!;
          const e = run[1]!;
          const dir = rng() < 0.5 ? -1 : 1;
          let a = -1;
          let b = -1;
          if (dir === -1) {
            if (s === 0 || lineBuf[s - 1] === 1) continue;
            a = s - 1;
            b = e - 1;
          } else {
            if (e >= h || lineBuf[e] === 1) continue;
            a = s;
            b = e;
          }
          if (fixed[a * w + c] !== -1 || fixed[b * w + c] !== -1) continue;
          const oldC = colCost[c]!;
          const oldRa = rowCost[a]!;
          const oldRb = rowCost[b]!;
          grid[a * w + c]! ^= 1;
          grid[b * w + c]! ^= 1;
          const newC = recomputeCol(grid, c);
          const newRa = recomputeRow(grid, a);
          const newRb = recomputeRow(grid, b);
          const delta = newC + newRa + newRb - (oldC + oldRa + oldRb);
          if (delta <= 0 || rng() < Math.exp(-delta / T)) {
            setCol(c, newC);
            setRow(a, newRa);
            setRow(b, newRb);
            if (total < bestTotal) {
              bestTotal = total;
              best = grid.slice();
            }
          } else {
            grid[a * w + c]! ^= 1;
            grid[b * w + c]! ^= 1;
          }
        }
        continue;
      }
      // Single targeted flip in a violated line.
      let r = -1;
      let c = -1;
      if (rng() < 0.05 || (vRows.length === 0 && vCols.length === 0)) {
        for (let t = 0; t < 8; t++) {
          const rr = (rng() * h) | 0;
          const cc = (rng() * w) | 0;
          if (fixed[rr * w + cc] === -1) {
            r = rr;
            c = cc;
            break;
          }
        }
        if (r < 0) continue;
      } else if (vRows.length > 0 && (vCols.length === 0 || rng() < 0.5)) {
        r = vRows[(rng() * vRows.length) | 0]!;
        for (let cc = 0; cc < w; cc++) lineBuf[cc] = grid[r * w + cc]!;
        const nc = annealCandidates(lineBuf, rows[r]!, w, cand);
        let pick = -1;
        for (let t = 0; t < nc; t++) {
          const cc = cand[(rng() * nc) | 0]!;
          if (fixed[r * w + cc] === -1) {
            pick = cc;
            break;
          }
        }
        if (pick < 0) {
          for (let t = 0; t < 8; t++) {
            const cc = (rng() * w) | 0;
            if (fixed[r * w + cc] === -1) {
              pick = cc;
              break;
            }
          }
        }
        if (pick < 0) continue;
        c = pick;
      } else {
        c = vCols[(rng() * vCols.length) | 0]!;
        for (let rr = 0; rr < h; rr++) lineBuf[rr] = grid[rr * w + c]!;
        const nc = annealCandidates(lineBuf, cols[c]!, h, cand);
        let pick = -1;
        for (let t = 0; t < nc; t++) {
          const rr = cand[(rng() * nc) | 0]!;
          if (fixed[rr * w + c] === -1) {
            pick = rr;
            break;
          }
        }
        if (pick < 0) {
          for (let t = 0; t < 8; t++) {
            const rr = (rng() * h) | 0;
            if (fixed[rr * w + c] === -1) {
              pick = rr;
              break;
            }
          }
        }
        if (pick < 0) continue;
        r = pick;
      }
      const oldR = rowCost[r]!;
      const oldC = colCost[c]!;
      for (let cc = 0; cc < w; cc++) rowBuf[cc] = grid[r * w + cc]!;
      rowBuf[c]! ^= 1;
      const newR = annealRunCost(rowBuf, rows[r]!, w);
      for (let rr = 0; rr < h; rr++) colBuf[rr] = grid[rr * w + c]!;
      colBuf[r]! ^= 1;
      const newC = annealRunCost(colBuf, cols[c]!, h);
      const delta = newR + newC - (oldR + oldC);
      if (delta <= 0 || rng() < Math.exp(-delta / T)) {
        grid[r * w + c]! ^= 1;
        setRow(r, newR);
        setCol(c, newC);
        if (total < bestTotal) {
          bestTotal = total;
          best = grid.slice();
        }
        if (total === 0) {
          st.grid = grid;
          st.bestGrid = grid;
          return true;
        }
      }
    }
  }
  if (best !== null) st.bestGrid = best;
  return false;
}

export function solvePuzzle(puzzle: Puzzle): Int8Array {
  const st: SolverState = {
    puzzle,
    grid: new Int8Array(puzzle.w * puzzle.h).fill(-1),
    lineBuf: new Int8Array(Math.max(puzzle.w, puzzle.h)),
    forced: new Int8Array(Math.max(puzzle.w, puzzle.h)),
    work: 0,
    aborted: false,
    probeDone: false,
    bestGrid: null,
  };
  if (propagate(st, null)) {
    for (let pass = 0; pass < 20 && !st.probeDone; pass++) {
      const res = probeStrong(st);
      if (res === -1) break;
      if (res === 0) break;
      if (res === 2) {
        st.probeDone = true;
        break;
      }
    }
    let unknowns = 0;
    for (let i = 0; i < st.grid.length; i++) if (st.grid[i] === -1) unknowns++;
    if (unknowns > 0 && !st.aborted) {
      if (unknowns > 200) {
        // A big puzzle propagation and probing cannot move, and depth-first
        // search thrashes there, so spend a bounded stochastic search on it
        // as a lottery ticket and keep the best grid it finds.
        if (!annealBig(st) && st.bestGrid !== null) st.grid = st.bestGrid;
      } else {
        search(st, st.grid);
      }
    }
  }
  // Whatever state we reached, emit it: unknown cells become empty, which
  // keeps the answer in the stated format even when a puzzle beats the budget.
  const out = st.grid;
  for (let i = 0; i < out.length; i++) if (out[i] === -1) out[i] = 0;
  return out;
}

// ---------------------------------------------------------------------------
// Driver: one run answers every instance under /input.
// ---------------------------------------------------------------------------

function main(): void {
  const ids = readdirSync(INPUT_DIR).sort();
  for (const id of ids) {
    const text = readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8');
    const puzzle = parsePuzzle(text);
    const grid = solvePuzzle(puzzle);
    const lines: string[] = [];
    for (let r = 0; r < puzzle.h; r++) {
      let row = '';
      for (let c = 0; c < puzzle.w; c++) {
        row += grid[r * puzzle.w + c] === 1 ? '#' : '.';
      }
      lines.push(row);
    }
    mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
    writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), lines.join('\n') + '\n');
  }
}

if (process.argv[1] !== undefined && import.meta.url === pathToFileURL(process.argv[1]).href) {
  main();
}
