// Nonogram solver.
// Small/medium puzzles: exact line propagation, probing (singleton consistency),
// then depth-first search. Large puzzles: belief propagation over the row/column
// line factors to estimate cell marginals, decimating the most confident cells
// and re-propagating, with probing/search as a finisher.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const IN = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const DEBUG = !!process.env.NONO_DEBUG;

// A line automaton: state (block j, run r) flattened; r=0 means between blocks.
interface Line {
  n: number;
  clue: number[];
  cells: Int32Array;
  trans0: Int16Array;
  trans1: Int16Array;
  accept: Uint8Array;
  states: number;
}

function makeLine(clue: number[], cells: Int32Array): Line {
  const m = clue.length;
  const id = new Map<number, number>();
  const trans0: number[] = [];
  const trans1: number[] = [];
  const accept: number[] = [];
  const get = (j: number, r: number): number => {
    const key = j * 128 + r;
    let v = id.get(key);
    if (v === undefined) {
      v = trans0.length;
      id.set(key, v);
      trans0.push(-1);
      trans1.push(-1);
      accept.push(0);
    }
    return v;
  };
  for (let j = 0; j <= m; j++) get(j, 0);
  for (let j = 0; j < m; j++) for (let r = 1; r <= clue[j]!; r++) get(j, r);
  for (let j = 0; j <= m; j++) {
    const s = get(j, 0);
    trans0[s] = s;
    trans1[s] = j < m ? get(j, 1) : -1;
    accept[s] = j === m ? 1 : 0;
  }
  for (let j = 0; j < m; j++) {
    for (let r = 1; r <= clue[j]!; r++) {
      const s = get(j, r);
      trans0[s] = r === clue[j] ? get(j + 1, 0) : -1;
      trans1[s] = r < clue[j]! ? get(j, r + 1) : -1;
      accept[s] = r === clue[j] && j === m - 1 ? 1 : 0;
    }
  }
  return {
    n: cells.length,
    clue,
    cells,
    trans0: Int16Array.from(trans0),
    trans1: Int16Array.from(trans1),
    accept: Uint8Array.from(accept),
    states: trans0.length,
  };
}

interface Puzzle {
  w: number;
  h: number;
  rows: Line[];
  cols: Line[];
  lines: Line[];
}

class Scratch {
  fwd: Float64Array;
  bwd: Float64Array;
  w0: Float64Array;
  w1: Float64Array;
  prefE: Int32Array;
  prefF: Int32Array;
  dpF: Uint8Array;
  dpB: Uint8Array;
  mark: Int32Array;
  constructor(maxN: number, maxS: number) {
    this.fwd = new Float64Array((maxN + 1) * maxS);
    this.bwd = new Float64Array((maxN + 1) * maxS);
    this.w0 = new Float64Array(maxN);
    this.w1 = new Float64Array(maxN);
    this.prefE = new Int32Array(maxN + 1);
    this.prefF = new Int32Array(maxN + 1);
    this.dpF = new Uint8Array(160 * 160);
    this.dpB = new Uint8Array(160 * 160);
    this.mark = new Int32Array(maxN + 1);
  }
}

const work = { n: 0 };

// Exact line solve on grid (0 unknown, 1 filled, 2 empty): writes every cell all
// placements agree on. Returns changed indices, or null on contradiction.
function solveLineExact(line: Line, grid: Int8Array, sc: Scratch): number[] | null {
  const { n, clue, cells } = line;
  const m = clue.length;
  const W = 160;
  const F = sc.dpF;
  const B = sc.dpB;
  const pE = sc.prefE;
  const pF = sc.prefF;
  for (let i = 0; i < n; i++) {
    const v = grid[cells[i]!]!;
    pE[i + 1] = pE[i]! + (v === 2 ? 1 : 0);
    pF[i + 1] = pF[i]! + (v === 1 ? 1 : 0);
  }
  const noEmpty = (a: number, b: number) => pE[b]! - pE[a]! === 0;
  const noFilled = (a: number, b: number) => pF[b]! - pF[a]! === 0;
  // F[j][i]: first j blocks fit in cells [0, i). B[j][i]: blocks j.. fit in [i, n).
  for (let i = 0; i <= n; i++) F[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= m; j++) {
    const len = clue[j - 1]!;
    F[j * W] = 0;
    for (let i = 1; i <= n; i++) {
      let ok = grid[cells[i - 1]!] !== 1 && F[j * W + i - 1] === 1;
      if (!ok) {
        const s = i - len;
        if (s >= 0 && noEmpty(s, i)) {
          ok =
            j === 1
              ? F[s] === 1
              : s >= 1 && grid[cells[s - 1]!] !== 1 && F[(j - 1) * W + s - 1] === 1;
        }
      }
      F[j * W + i] = ok ? 1 : 0;
    }
  }
  if (!F[m * W + n]) return null;
  for (let i = 0; i <= n; i++) B[m * W + i] = noFilled(i, n) ? 1 : 0;
  for (let j = m - 1; j >= 0; j--) {
    const len = clue[j]!;
    B[j * W + n] = 0;
    for (let i = n - 1; i >= 0; i--) {
      let ok = grid[cells[i]!] !== 1 && B[j * W + i + 1] === 1;
      if (!ok) {
        const e = i + len;
        if (e <= n && noEmpty(i, e)) {
          ok =
            j === m - 1
              ? B[m * W + e] === 1
              : e < n && grid[cells[e]!] !== 1 && B[(j + 1) * W + e + 1] === 1;
        }
      }
      B[j * W + i] = ok ? 1 : 0;
    }
  }
  const mark = sc.mark;
  mark.fill(0, 0, n + 1);
  for (let j = 0; j < m; j++) {
    const len = clue[j]!;
    for (let s = 0; s + len <= n; s++) {
      const e = s + len;
      if (!noEmpty(s, e)) continue;
      const left =
        j === 0 ? F[s] === 1 : s >= 1 && grid[cells[s - 1]!] !== 1 && F[j * W + s - 1] === 1;
      if (!left) continue;
      const right =
        j === m - 1
          ? B[m * W + e] === 1
          : e < n && grid[cells[e]!] !== 1 && B[(j + 1) * W + e + 1] === 1;
      if (!right) continue;
      mark[s]!++;
      mark[e]!--;
    }
  }
  const changed: number[] = [];
  let run = 0;
  for (let c = 0; c < n; c++) {
    run += mark[c]!;
    const idx = cells[c]!;
    if (grid[idx] !== 0) continue;
    const can1 = run > 0;
    let can0 = false;
    for (let j = 0; j <= m; j++) {
      if (F[j * W + c] === 1 && B[j * W + c + 1] === 1) {
        can0 = true;
        break;
      }
    }
    if (!can0 && !can1) return null;
    if (can0 !== can1) {
      grid[idx] = can1 ? 1 : 2;
      changed.push(idx);
    }
  }
  return changed;
}

// Line propagation to a fixed point: 'solved' | 'stuck' | 'contradiction'.
function propagate(p: Puzzle, grid: Int8Array, sc: Scratch, seedLines?: number[]): string {
  const inQ = new Uint8Array(p.lines.length);
  const queue: number[] = [];
  const push = (li: number) => {
    if (!inQ[li]) {
      inQ[li] = 1;
      queue.push(li);
    }
  };
  if (seedLines) seedLines.forEach(push);
  else for (let i = 0; i < p.lines.length; i++) push(i);
  for (let qi = 0; qi < queue.length; qi++) {
    const li = queue[qi]!;
    inQ[li] = 0;
    work.n++;
    const changed = solveLineExact(p.lines[li]!, grid, sc);
    if (changed === null) return 'contradiction';
    for (const idx of changed) {
      const x = idx % p.w;
      const y = (idx / p.w) | 0;
      push(li < p.h ? p.h + x : y);
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === 0) return 'stuck';
  return 'solved';
}

function unknownCount(grid: Int8Array): number {
  let n = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === 0) n++;
  return n;
}

// Probing: try each unknown cell both ways; a contradicting value is ruled out,
// and cells both trials agree on are set. Repeats until nothing moves or the
// work budget (line solves) is spent.
function probe(p: Puzzle, grid: Int8Array, sc: Scratch, budget: number): string {
  const start = work.n;
  let st = propagate(p, grid, sc);
  if (st !== 'stuck') return st;
  for (let moved = true; moved; ) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== 0) continue;
      if (work.n - start > budget) return 'stuck';
      const x = cell % p.w;
      const y = (cell / p.w) | 0;
      const trials: { g: Int8Array; st: string }[] = [];
      for (const v of [1, 2]) {
        const g = grid.slice();
        g[cell] = v;
        trials.push({ g, st: propagate(p, g, sc, [y, p.h + x]) });
      }
      const [a, b] = trials as [{ g: Int8Array; st: string }, { g: Int8Array; st: string }];
      if (a.st === 'solved') {
        grid.set(a.g);
        return 'solved';
      }
      if (a.st === 'contradiction' && b.st === 'contradiction') return 'contradiction';
      if (a.st === 'contradiction' || b.st === 'contradiction') {
        grid.set(a.st === 'contradiction' ? b.g : a.g);
        moved = true;
        if (unknownCount(grid) === 0) return 'solved';
        continue;
      }
      let changed = false;
      const seed = new Set<number>();
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] === 0 && a.g[i] !== 0 && a.g[i] === b.g[i]) {
          grid[i] = a.g[i]!;
          changed = true;
          seed.add((i / p.w) | 0);
          seed.add(p.h + (i % p.w));
        }
      }
      if (changed) {
        moved = true;
        st = propagate(p, grid, sc, [...seed]);
        if (st !== 'stuck') return st;
      }
    }
  }
  return 'stuck';
}

// Depth-first search branching on a cell of the line with fewest unknowns,
// with probing at nodes when the remainder is small enough to afford it.
function dfs(p: Puzzle, grid: Int8Array, sc: Scratch, budget: number): Int8Array | null {
  const start = work.n;
  const visit = (g: Int8Array): Int8Array | null => {
    if (work.n - start > budget) return null;
    const unk = unknownCount(g);
    const st = unk <= 400 ? probe(p, g, sc, budget - (work.n - start)) : propagate(p, g, sc);
    if (st === 'contradiction') return null;
    if (st === 'solved') return g;
    let best = -1;
    let bestCount = Infinity;
    for (const line of p.lines) {
      let cnt = 0;
      let first = -1;
      for (const idx of line.cells) {
        if (g[idx] === 0) {
          cnt++;
          if (first < 0) first = idx;
        }
      }
      if (cnt > 0 && cnt < bestCount) {
        bestCount = cnt;
        best = first;
      }
    }
    if (best < 0) return null;
    for (const v of [1, 2]) {
      const gg = g.slice();
      gg[best] = v;
      const r = visit(gg);
      if (r) return r;
      if (work.n - start > budget) return null;
    }
    return null;
  };
  return visit(grid);
}

// One BP line update: given incoming log-odds from the other factor for each
// cell, compute this line's outgoing log-odds message to each cell.
function bpLine(
  line: Line,
  grid: Int8Array,
  incoming: Float64Array,
  outgoing: Float64Array,
  sc: Scratch,
  damping: number,
): number {
  work.n++;
  const { n, states: S, trans0, trans1, accept, cells } = line;
  const f = sc.fwd;
  const b = sc.bwd;
  const w0 = sc.w0;
  const w1 = sc.w1;
  for (let i = 0; i < n; i++) {
    const idx = cells[i]!;
    const known = grid[idx]!;
    if (known === 1) {
      w0[i] = 0;
      w1[i] = 1;
    } else if (known === 2) {
      w0[i] = 1;
      w1[i] = 0;
    } else {
      const a = Math.max(-20, Math.min(20, incoming[idx]!));
      w0[i] = 1;
      w1[i] = Math.exp(a);
    }
  }
  f.fill(0, 0, (n + 1) * S);
  b.fill(0, 0, (n + 1) * S);
  f[0] = 1;
  for (let i = 0; i < n; i++) {
    const base = i * S;
    const next = (i + 1) * S;
    let mx = 0;
    for (let s = 0; s < S; s++) {
      const cur = f[base + s]!;
      if (!cur) continue;
      const t0 = trans0[s]!;
      if (t0 >= 0 && w0[i]) f[next + t0]! += cur * w0[i]!;
      const t1 = trans1[s]!;
      if (t1 >= 0 && w1[i]) f[next + t1]! += cur * w1[i]!;
    }
    for (let s = 0; s < S; s++) if (f[next + s]! > mx) mx = f[next + s]!;
    if (mx > 0) for (let s = 0; s < S; s++) f[next + s]! /= mx;
  }
  for (let s = 0; s < S; s++) b[n * S + s] = accept[s]!;
  for (let i = n - 1; i >= 0; i--) {
    const base = i * S;
    const next = (i + 1) * S;
    let mx = 0;
    for (let s = 0; s < S; s++) {
      let v = 0;
      const t0 = trans0[s]!;
      if (t0 >= 0 && w0[i]) v += w0[i]! * b[next + t0]!;
      const t1 = trans1[s]!;
      if (t1 >= 0 && w1[i]) v += w1[i]! * b[next + t1]!;
      b[base + s] = v;
      if (v > mx) mx = v;
    }
    if (mx > 0) for (let s = 0; s < S; s++) b[base + s]! /= mx;
  }
  let maxChange = 0;
  for (let i = 0; i < n; i++) {
    const idx = cells[i]!;
    if (grid[idx] !== 0) continue;
    const base = i * S;
    const next = (i + 1) * S;
    let z0 = 0;
    let z1 = 0;
    for (let s = 0; s < S; s++) {
      const cur = f[base + s]!;
      if (!cur) continue;
      const t0 = trans0[s]!;
      if (t0 >= 0) z0 += cur * b[next + t0]!;
      const t1 = trans1[s]!;
      if (t1 >= 0) z1 += cur * b[next + t1]!;
    }
    let msg = Math.log((z1 + 1e-300) / (z0 + 1e-300));
    msg = Math.max(-30, Math.min(30, msg));
    const old = outgoing[idx]!;
    const nv = damping * old + (1 - damping) * msg;
    outgoing[idx] = nv;
    const ch = Math.abs(nv - old);
    if (ch > maxChange) maxChange = ch;
  }
  return maxChange;
}

interface BpOpts {
  damping: number;
  batchCap: number;
  threshold: number;
  stopUnknown: number;
  perturb: number;
  seed: number;
}

// Belief propagation + decimation for large puzzles. Returns the grid with a
// status: 'solved', 'partial' (unknowns at/below the stop threshold), or
// 'contradiction' (a decimated cell was wrong).
function bpDecimate(
  p: Puzzle,
  grid: Int8Array,
  sc: Scratch,
  opts: BpOpts,
): { grid: Int8Array; status: string } {
  const msgR = new Float64Array(p.w * p.h);
  const msgC = new Float64Array(p.w * p.h);
  if (opts.perturb > 0) {
    let a = opts.seed >>> 0;
    const rand = () => {
      a = (a + 0x6d2b79f5) >>> 0;
      let t = a;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
    for (let i = 0; i < msgR.length; i++) {
      msgR[i] = (rand() - 0.5) * opts.perturb;
      msgC[i] = (rand() - 0.5) * opts.perturb;
    }
  }
  for (let round = 0; round < 400; round++) {
    const maxIter = round === 0 ? 80 : 18;
    for (let iter = 0; iter < maxIter; iter++) {
      let change = 0;
      for (const line of p.rows) change = Math.max(change, bpLine(line, grid, msgC, msgR, sc, opts.damping));
      for (const line of p.cols) change = Math.max(change, bpLine(line, grid, msgR, msgC, sc, opts.damping));
      if (change < 0.02) break;
    }
    const cand: { idx: number; l: number }[] = [];
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] === 0) cand.push({ idx: i, l: msgR[i]! + msgC[i]! });
    }
    if (cand.length === 0) return { grid, status: 'solved' };
    if (cand.length <= opts.stopUnknown) return { grid, status: 'partial' };
    cand.sort((a, b) => Math.abs(b.l) - Math.abs(a.l));
    const confident = cand.filter((c) => Math.abs(c.l) > opts.threshold).length;
    const batch = Math.max(1, Math.min(confident, opts.batchCap));
    if (DEBUG) {
      console.error(
        `bp round ${round} unknown ${cand.length} confident ${confident} top|l| ${Math.abs(cand[0]!.l).toFixed(2)} batch ${batch}`,
      );
    }
    const seed = new Set<number>();
    for (let k = 0; k < Math.min(batch, cand.length); k++) {
      const { idx, l } = cand[k]!;
      grid[idx] = l > 0 ? 1 : 2;
      seed.add((idx / p.w) | 0);
      seed.add(p.h + (idx % p.w));
    }
    const st = propagate(p, grid, sc, [...seed]);
    if (st === 'contradiction') return { grid, status: 'contradiction' };
    if (st === 'solved') return { grid, status: 'solved' };
  }
  return { grid, status: 'partial' };
}

function solveOne(p: Puzzle, attemptFrom: number, attemptTo: number, workCap: number): Int8Array {
  const maxN = Math.max(p.w, p.h);
  const maxS = Math.max(...p.lines.map((l) => l.states));
  const sc = new Scratch(maxN, maxS);
  const grid = new Int8Array(p.w * p.h);
  const area = p.w * p.h;
  let st = propagate(p, grid, sc);
  if (DEBUG) console.error(`propagate ${st} unknown ${unknownCount(grid)}/${area} work ${work.n}`);
  if (st === 'solved') return grid;

  if (unknownCount(grid) <= 300) {
    if (attemptFrom > 0) return grid;
    st = probe(p, grid, sc, 120000);
    if (DEBUG) console.error(`probe ${st} unknown ${unknownCount(grid)} work ${work.n}`);
    if (st === 'solved') return grid;
    const r = dfs(p, grid.slice(), sc, 200000);
    if (r) return r;
    return grid;
  }

  const stop = (frac: number) => Math.max(40, Math.round(area * frac));
  const attempts: BpOpts[] = [
        { damping: 0.4, batchCap: 300, threshold: 5, stopUnknown: stop(0.16), perturb: 0, seed: 1 },
        { damping: 0.4, batchCap: 300, threshold: 5, stopUnknown: stop(0.04), perturb: 0, seed: 2 },
        { damping: 0.2, batchCap: 100, threshold: 4, stopUnknown: stop(0.1), perturb: 0, seed: 3 },
        { damping: 0.6, batchCap: 50, threshold: 6, stopUnknown: stop(0.06), perturb: 0.6, seed: 12345 },
        { damping: 0.3, batchCap: 30, threshold: 3, stopUnknown: stop(0.04), perturb: 1.2, seed: 67890 },
      ];
  let fallback = grid;
  for (const opts of attempts.slice(attemptFrom, attemptTo)) {
    if (work.n > workCap) break;
    const bp = bpDecimate(p, grid.slice(), sc, opts);
    if (DEBUG) {
      console.error(`bp attempt ${JSON.stringify(opts)} -> ${bp.status} unknown ${unknownCount(bp.grid)} work ${work.n}`);
    }
    if (bp.status === 'solved') return bp.grid;
    if (bp.status !== 'partial') continue;
    fallback = bp.grid;
    const base = bp.grid.slice();
    st = probe(p, base, sc, 60000);
    if (DEBUG) console.error(`probe-after-bp ${st} unknown ${unknownCount(base)} work ${work.n}`);
    if (st === 'solved') return base;
    if (st !== 'contradiction') {
      const r = dfs(p, base.slice(), sc, 100000);
      if (r) return r;
    }
  }
  return fallback;
}

function readPuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [w, h] = lines[0]!.split(' ').map(Number) as [number, number];
  const clue = (s: string) => (s.trim() === '0' ? [] : s.trim().split(/\s+/).map(Number));
  const rowClues = lines.slice(1, 1 + h).map(clue);
  const colClues = lines.slice(1 + h, 1 + h + w).map(clue);
  const rows: Line[] = [];
  const cols: Line[] = [];
  for (let y = 0; y < h; y++) {
    const cells = new Int32Array(w);
    for (let x = 0; x < w; x++) cells[x] = y * w + x;
    rows.push(makeLine(rowClues[y]!, cells));
  }
  for (let x = 0; x < w; x++) {
    const cells = new Int32Array(h);
    for (let y = 0; y < h; y++) cells[y] = y * w + x;
    cols.push(makeLine(colClues[x]!, cells));
  }
  return { w, h, rows, cols, lines: [...rows, ...cols] };
}

const ids = readdirSync(IN).sort();
const puzzles = ids.map((id) => readPuzzle(readFileSync(join(IN, id, 'puzzle.txt'), 'utf8')));
const results: Int8Array[] = [];
// First pass: one BP attempt per hard puzzle, so every puzzle gets a fair
// share of the wall. Second pass: remaining attempts for unsolved puzzles,
// within a global deterministic work budget.
for (let i = 0; i < ids.length; i++) {
  const t0 = Date.now();
  results.push(solveOne(puzzles[i]!, 0, 1, 850000));
  if (DEBUG) console.error(`${ids[i]} pass1 ${Date.now() - t0}ms work ${work.n}`);
}
for (let i = 0; i < ids.length; i++) {
  if (unknownCount(results[i]!) === 0 || work.n > 850000) continue;
  const t0 = Date.now();
  const r = solveOne(puzzles[i]!, 1, 5, 850000);
  if (unknownCount(r) < unknownCount(results[i]!)) results[i] = r;
  if (DEBUG) console.error(`${ids[i]} pass2 ${Date.now() - t0}ms work ${work.n}`);
}
for (let i = 0; i < ids.length; i++) {
  const id = ids[i]!;
  const p = puzzles[i]!;
  const grid = results[i]!;
  const rows: string[] = [];
  for (let y = 0; y < p.h; y++) {
    let row = '';
    for (let x = 0; x < p.w; x++) row += grid[y * p.w + x] === 1 ? '#' : '.';
    rows.push(row);
  }
  mkdirSync(join(OUT, id), { recursive: true });
  writeFileSync(join(OUT, id, 'solution.txt'), rows.join('\n') + '\n');
}
