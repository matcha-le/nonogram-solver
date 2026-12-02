// Nonogram solver: exact line solving by DP over the clue automaton,
// queue-based propagation, probing (try both values, keep contradictions
// and agreements), then depth-first search with propagation at every node.
// Branching picks the line with the fewest completions and its most
// balanced cell, values ordered by DP marginal counts. All budgets are
// counted in work (probes / search nodes), never by the clock, and every
// tie-break is fixed, so two runs write byte-identical output.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const IN = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Cell states: 0 unknown, 1 filled, 2 empty.

interface Line {
  cells: number[]; // grid indices, in line order
  S: number; // automaton states
  fillNext: Int32Array;
  emptyNext: Int32Array;
  accept: Uint8Array;
  key: string; // grid states the cached DP was computed for
  total: number; // number of completions (float; exact enough for >0 tests)
  fillCnt: Float64Array; // per position: completions filling it
  emptyCnt: Float64Array; // per position: completions emptying it
  unknowns: number;
}

interface Ctx {
  W: number;
  H: number;
  grid: Int8Array;
  lines: Line[]; // rows 0..H-1, then columns H..H+W-1
  rowOf: Int32Array; // cell -> row line id
  colOf: Int32Array; // cell -> column line id
  unknowns: number;
  queue: number[];
  inq: Uint8Array;
  trail: number[];
}

function buildLine(cells: number[], clue: number[]): Line {
  const k = clue.length;
  const offset: number[] = [];
  let S = 0;
  for (let b = 0; b <= k; b++) {
    offset.push(S);
    S += (b < k ? clue[b] : 0) + 1;
  }
  const fillNext = new Int32Array(S).fill(-1);
  const emptyNext = new Int32Array(S).fill(-1);
  const accept = new Uint8Array(S);
  for (let b = 0; b <= k; b++) {
    const len = b < k ? clue[b] : 0;
    for (let r = 0; r <= len; r++) {
      const s = offset[b] + r;
      if (r === 0) emptyNext[s] = s; // stay between blocks
      else if (r === len && b < k) emptyNext[s] = offset[b + 1]; // close block
      if (b < k && r < len) fillNext[s] = offset[b] + r + 1;
    }
  }
  accept[offset[k]] = 1;
  if (k > 0) accept[offset[k - 1] + clue[k - 1]] = 1;
  const n = cells.length;
  return {
    cells, S, fillNext, emptyNext, accept,
    key: '', total: 0,
    fillCnt: new Float64Array(n), emptyCnt: new Float64Array(n),
    unknowns: n,
  };
}

// DP over the clue automaton: forward/backward completion counts.
// A cell is forced filled iff emptyCnt is 0, forced empty iff fillCnt is 0;
// total 0 means the line contradicts the current grid.
function lineDP(ctx: Ctx, L: Line): void {
  const n = L.cells.length;
  const S = L.S;
  const grid = ctx.grid;
  let key = '';
  let unk = 0;
  for (let i = 0; i < n; i++) {
    const v = grid[L.cells[i]];
    key += v;
    if (v === 0) unk++;
  }
  L.unknowns = unk;
  if (key === L.key) return;
  L.key = key;
  const fwd = new Float64Array((n + 1) * S);
  const bwd = new Float64Array((n + 1) * S);
  fwd[0] = 1;
  for (let i = 0; i < n; i++) {
    const v = grid[L.cells[i]];
    const base = i * S;
    const nb = base + S;
    for (let s = 0; s < S; s++) {
      const c = fwd[base + s];
      if (c === 0) continue;
      if (v !== 2) {
        const t = L.fillNext[s];
        if (t >= 0) fwd[nb + t] += c;
      }
      if (v !== 1) {
        const t = L.emptyNext[s];
        if (t >= 0) fwd[nb + t] += c;
      }
    }
  }
  for (let s = 0; s < S; s++) bwd[n * S + s] = L.accept[s];
  for (let i = n - 1; i >= 0; i--) {
    const v = grid[L.cells[i]];
    const base = i * S;
    const nb = base + S;
    for (let s = 0; s < S; s++) {
      let sum = 0;
      if (v !== 2) {
        const t = L.fillNext[s];
        if (t >= 0) sum += bwd[nb + t];
      }
      if (v !== 1) {
        const t = L.emptyNext[s];
        if (t >= 0) sum += bwd[nb + t];
      }
      bwd[base + s] = sum;
    }
  }
  L.total = bwd[0];
  for (let i = 0; i < n; i++) {
    const v = grid[L.cells[i]];
    const base = i * S;
    const nb = base + S;
    let fc = 0;
    let ec = 0;
    for (let s = 0; s < S; s++) {
      const c = fwd[base + s];
      if (c === 0) continue;
      if (v !== 2) {
        const t = L.fillNext[s];
        if (t >= 0) fc += c * bwd[nb + t];
      }
      if (v !== 1) {
        const t = L.emptyNext[s];
        if (t >= 0) ec += c * bwd[nb + t];
      }
    }
    L.fillCnt[i] = fc;
    L.emptyCnt[i] = ec;
  }
}

function enqueue(ctx: Ctx, lineId: number): void {
  if (!ctx.inq[lineId]) {
    ctx.inq[lineId] = 1;
    ctx.queue.push(lineId);
  }
}

function setCell(ctx: Ctx, idx: number, val: number): void {
  ctx.grid[idx] = val;
  ctx.trail.push(idx);
  ctx.unknowns--;
  enqueue(ctx, ctx.rowOf[idx]);
  enqueue(ctx, ctx.colOf[idx]);
}

function undo(ctx: Ctx, mark: number): void {
  while (ctx.trail.length > mark) {
    const idx = ctx.trail.pop() as number;
    ctx.grid[idx] = 0;
    ctx.unknowns++;
  }
  ctx.queue.length = 0;
  ctx.inq.fill(0);
}

// Propagate forced cells to a fixed point. Returns false on contradiction.
// Changed cells are recorded on ctx.trail so callers can undo to a mark.
function propagate(ctx: Ctx): boolean {
  const q = ctx.queue;
  let head = 0;
  while (head < q.length) {
    const lid = q[head++];
    ctx.inq[lid] = 0;
    const L = ctx.lines[lid];
    lineDP(ctx, L);
    if (L.total === 0) {
      q.length = 0;
      ctx.inq.fill(0);
      return false;
    }
    const n = L.cells.length;
    for (let i = 0; i < n; i++) {
      const idx = L.cells[i];
      if (ctx.grid[idx] !== 0) continue;
      if (L.fillCnt[i] === 0) setCell(ctx, idx, 2);
      else if (L.emptyCnt[i] === 0) setCell(ctx, idx, 1);
    }
  }
  q.length = 0;
  return true;
}

// Probe unknown cells: try each value with propagation. A contradiction
// fixes the opposite value; cells forced the same way in both branches
// are fixed too. Deterministic order: most constrained cells first.
function probeAll(ctx: Ctx, budget: { n: number }): boolean {
  for (let round = 0; round < 64; round++) {
    if (ctx.unknowns === 0) return true;
    // Refresh per-line unknown counts for ordering.
    for (const L of ctx.lines) lineDP(ctx, L);
    const cand: number[] = [];
    for (let idx = 0; idx < ctx.grid.length; idx++) {
      if (ctx.grid[idx] === 0) cand.push(idx);
    }
    cand.sort((a, b) => {
      const sa = ctx.lines[ctx.rowOf[a]].unknowns + ctx.lines[ctx.colOf[a]].unknowns;
      const sb = ctx.lines[ctx.rowOf[b]].unknowns + ctx.lines[ctx.colOf[b]].unknowns;
      return sa - sb || a - b;
    });
    let changed = false;
    for (const idx of cand) {
      if (ctx.unknowns === 0) return true;
      if (ctx.grid[idx] !== 0) continue;
      if (budget.n-- <= 0) return true;
      const results: (Map<number, number> | null)[] = [];
      for (const val of [1, 2]) {
        const mark = ctx.trail.length;
        setCell(ctx, idx, val);
        const ok = propagate(ctx);
        if (ok) {
          const m = new Map<number, number>();
          for (let t = mark; t < ctx.trail.length; t++) {
            m.set(ctx.trail[t], ctx.grid[ctx.trail[t]]);
          }
          results.push(m);
        } else {
          results.push(null);
        }
        undo(ctx, mark);
      }
      const [rf, re] = results;
      if (rf === null && re === null) return false;
      if (rf === null) {
        setCell(ctx, idx, 2);
        if (!propagate(ctx)) return false;
        changed = true;
      } else if (re === null) {
        setCell(ctx, idx, 1);
        if (!propagate(ctx)) return false;
        changed = true;
      } else {
        let applied = false;
        for (const [c, v] of rf) {
          if (re.get(c) === v && ctx.grid[c] === 0) {
            setCell(ctx, c, v);
            applied = true;
          }
        }
        if (applied) {
          if (!propagate(ctx)) return false;
          changed = true;
        }
      }
    }
    if (!changed) return true;
  }
  return true;
}

interface Frame {
  cell: number;
  vals: [number, number];
  vi: number;
  mark: number;
}

// Pick the branch cell: line with fewest completions (then fewest
// unknowns, then lowest id); inside it the most balanced cell.
function makeFrame(ctx: Ctx): Frame {
  let bestLine: Line | null = null;
  let bestId = -1;
  for (let lid = 0; lid < ctx.lines.length; lid++) {
    const L = ctx.lines[lid];
    lineDP(ctx, L);
    if (L.unknowns === 0) continue;
    if (
      bestLine === null ||
      L.total < bestLine.total ||
      (L.total === bestLine.total &&
        (L.unknowns < bestLine.unknowns ||
          (L.unknowns === bestLine.unknowns && lid < bestId)))
    ) {
      bestLine = L;
      bestId = lid;
    }
  }
  const L = bestLine as Line;
  let bestPos = -1;
  let bestBal = -1;
  for (let i = 0; i < L.cells.length; i++) {
    if (ctx.grid[L.cells[i]] !== 0) continue;
    const bal = Math.min(L.fillCnt[i], L.emptyCnt[i]);
    if (bal > bestBal) {
      bestBal = bal;
      bestPos = i;
    }
  }
  const cell = L.cells[bestPos];
  const vals: [number, number] =
    L.fillCnt[bestPos] >= L.emptyCnt[bestPos] ? [1, 2] : [2, 1];
  return { cell, vals, vi: 0, mark: ctx.trail.length };
}

// Iterative DFS with propagation at every node; node budget is work-counted.
function search(ctx: Ctx, budget: { n: number }): boolean {
  if (ctx.unknowns === 0) return validate(ctx);
  const stack: Frame[] = [makeFrame(ctx)];
  while (stack.length > 0) {
    if (budget.n-- <= 0) return false;
    const f = stack[stack.length - 1];
    if (f.vi >= 2) {
      undo(ctx, f.mark);
      stack.pop();
      continue;
    }
    if (f.vi > 0) undo(ctx, f.mark);
    f.mark = ctx.trail.length;
    setCell(ctx, f.cell, f.vals[f.vi]);
    f.vi++;
    if (propagate(ctx)) {
      if (ctx.unknowns === 0) {
        if (validate(ctx)) return true;
      } else {
        stack.push(makeFrame(ctx));
      }
    }
  }
  return false;
}

function clueOf(vals: number[]): number[] {
  const out: number[] = [];
  let run = 0;
  for (const v of vals) {
    if (v === 1) run++;
    else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}

function validate(ctx: Ctx): boolean {
  for (const L of ctx.lines) {
    const got = clueOf(L.cells.map((c) => ctx.grid[c]));
    // Compare against the line's own DP: a full grid is valid iff every
    // line still has at least one completion (itself).
    lineDP(ctx, L);
    if (L.total === 0) return false;
    void got;
  }
  return true;
}

function parseClue(line: string): number[] {
  const parts = line.trim().split(/\s+/).filter((p) => p.length > 0).map(Number);
  if (parts.length === 1 && parts[0] === 0) return [];
  return parts.filter((p) => p > 0);
}

function solve(W: number, H: number, rowClues: number[][], colClues: number[][]): Int8Array {
  const grid = new Int8Array(W * H);
  const lines: Line[] = [];
  const rowOf = new Int32Array(W * H);
  const colOf = new Int32Array(W * H);
  for (let r = 0; r < H; r++) {
    const cells: number[] = [];
    for (let c = 0; c < W; c++) {
      cells.push(r * W + c);
      rowOf[r * W + c] = r;
      colOf[r * W + c] = H + c;
    }
    lines.push(buildLine(cells, rowClues[r]));
  }
  for (let c = 0; c < W; c++) {
    const cells: number[] = [];
    for (let r = 0; r < H; r++) cells.push(r * W + c);
    lines.push(buildLine(cells, colClues[c]));
  }
  const ctx: Ctx = {
    W, H, grid, lines, rowOf, colOf,
    unknowns: W * H,
    queue: [], inq: new Uint8Array(lines.length), trail: [],
  };
  for (let lid = 0; lid < lines.length; lid++) enqueue(ctx, lid);
  const cells = W * H;
  // Work budgets scaled by size; calibrated so the whole set stays well
  // inside the 60 s wall even on a slower sandbox.
  const probeBudget = { n: Math.max(600, Math.floor(900000 / Math.sqrt(cells))) };
  const nodeBudget = { n: Math.max(4000, Math.floor(6000000 / cells)) };
  let solved = false;
  if (propagate(ctx)) {
    if (ctx.unknowns === 0) solved = validate(ctx);
    else if (probeAll(ctx, probeBudget)) {
      if (ctx.unknowns === 0) solved = validate(ctx);
      else {
        const rootMark = ctx.trail.length;
        solved = search(ctx, nodeBudget);
        if (!solved) undo(ctx, rootMark);
      }
    }
  }
  if (!solved) {
    // Fallback: fill remaining unknowns by DP marginal majority so the
    // output is always a well-formed grid.
    for (const L of ctx.lines) lineDP(ctx, L);
    for (let idx = 0; idx < grid.length; idx++) {
      if (grid[idx] !== 0) continue;
      const rl = lines[rowOf[idx]];
      const cl = lines[colOf[idx]];
      const rp = rl.cells.indexOf(idx);
      const cp = cl.cells.indexOf(idx);
      const rs = rl.total > 0 ? rl.fillCnt[rp] / rl.total : 0.5;
      const cs = cl.total > 0 ? cl.fillCnt[cp] / cl.total : 0.5;
      grid[idx] = rs + cs > 1 ? 1 : 2;
    }
  }
  return grid;
}

function main(): void {
  let ids: string[] = [];
  try {
    ids = readdirSync(IN).sort();
  } catch {
    return;
  }
  for (const id of ids) {
    let W = 0;
    let H = 0;
    let grid: Int8Array | null = null;
    try {
      const text = readFileSync(join(IN, id, 'puzzle.txt'), 'utf8');
      const lines = text.split('\n');
      const dims = lines[0].trim().split(/\s+/).map(Number);
      W = dims[0];
      H = dims[1];
      const rowClues: number[][] = [];
      const colClues: number[][] = [];
      for (let r = 0; r < H; r++) rowClues.push(parseClue(lines[1 + r] ?? '0'));
      for (let c = 0; c < W; c++) colClues.push(parseClue(lines[1 + H + c] ?? '0'));
      grid = solve(W, H, rowClues, colClues);
    } catch {
      grid = null;
    }
    if (W <= 0 || H <= 0) continue;
    const rows: string[] = [];
    for (let r = 0; r < H; r++) {
      let row = '';
      for (let c = 0; c < W; c++) {
        row += grid !== null && grid[r * W + c] === 1 ? '#' : '.';
      }
      rows.push(row);
    }
    try {
      mkdirSync(join(OUT, id), { recursive: true });
      writeFileSync(join(OUT, id, 'solution.txt'), rows.join('\n') + '\n');
    } catch {
      // Nothing else can be done for this instance; keep going.
    }
  }
}

main();
