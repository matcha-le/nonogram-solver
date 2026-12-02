// Nonogram solver v2 (scratch): exact DP line solving + propagation,
// belief propagation over line marginals with confidence fixing, probing,
// DFS with belief-guided branching, min-conflicts local-search fallback.
// All budgets counted in work; deterministic throughout.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const IN = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const STAT = false;

// Cell states: 0 unknown, 1 filled, 2 empty.


interface Line {
  cells: number[];
  clue: number[];
  S: number;
  fillNext: Int32Array;
  emptyNext: Int32Array;
  accept: Uint8Array;
  snap: Int8Array; // grid states the cached exact DP was computed for
  hasSnap: boolean;
  total: number;
  ok: boolean;
  countsOk: boolean;
  canFill: Uint8Array;
  canEmpty: Uint8Array;
  fillCnt: Float64Array;
  emptyCnt: Float64Array;
  unknowns: number;
  fwd: Float64Array;
  bwd: Float64Array;
  // O(n*k) placement-DP buffers: R/B reachability, CR/CB counts over
  // (position, blocks placed) ready states.
  R: Uint8Array;
  B: Uint8Array;
  CR: Float64Array;
  CB: Float64Array;
  prefBad: Int32Array;
  diff: Int32Array;
  fdiff: Float64Array;
  lo: Int32Array; // per-block start bounds (range branching)
  hi: Int32Array;
  bLo: Int32Array; // feasible block-count range per position
  bHi: Int32Array;
}

interface Ctx {
  W: number;
  H: number;
  grid: Int8Array;
  lines: Line[];
  rowOf: Int32Array;
  colOf: Int32Array;
  rowPos: Int32Array; // cell -> position within its row line
  colPos: Int32Array;
  unknowns: number;
  lastConflict: number;
  lastConflictLine: number;
  cellTag: Int32Array;
  curDepth: number;
  queue: number[];
  inq: Uint8Array;
  trail: number[];
  rMsg: Float64Array;
  cMsg: Float64Array;
  belief: Float64Array; // log-odds filled
  jitter: Float64Array; // per-restart ordering jitter added to belief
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
      if (r === 0) emptyNext[s] = s;
      else if (r === len && b < k) emptyNext[s] = offset[b + 1];
      if (b < k && r < len) fillNext[s] = offset[b] + r + 1;
    }
  }
  accept[offset[k]] = 1;
  if (k > 0) accept[offset[k - 1] + clue[k - 1]] = 1;
  const n = cells.length;
  return {
    cells, clue, S, fillNext, emptyNext, accept,
    snap: new Int8Array(n), hasSnap: false, total: 0, ok: true, countsOk: false,
    canFill: new Uint8Array(n), canEmpty: new Uint8Array(n),
    fillCnt: new Float64Array(n), emptyCnt: new Float64Array(n),
    unknowns: n,
    fwd: new Float64Array((n + 1) * S), bwd: new Float64Array((n + 1) * S),
    R: new Uint8Array((n + 1) * (k + 1)), B: new Uint8Array((n + 1) * (k + 1)),
    CR: new Float64Array((n + 1) * (k + 1)), CB: new Float64Array((n + 1) * (k + 1)),
    prefBad: new Int32Array(n + 1), diff: new Int32Array(n + 1),
    fdiff: new Float64Array(n + 1),
    lo: Int32Array.from(clue, (_, b) => {
      let m = b;
      for (let j = 0; j < b; j++) m += clue[j];
      return m;
    }),
    hi: Int32Array.from(clue, (_, b) => {
      let m = n - (k - b - 1);
      for (let j = b; j < k; j++) m -= clue[j];
      return m;
    }),
    bLo: Int32Array.from({ length: n + 1 }, (_, i) => {
      for (let b = 0; b <= k; b++) {
        let need = k - b - 1;
        for (let j = b; j < k; j++) need += clue[j];
        if (need <= n - i) return b;
      }
      return k;
    }),
    bHi: Int32Array.from({ length: n + 1 }, (_, i) => {
      if (i === n) return k;
      let best = 0;
      for (let b = 0; b <= k; b++) {
        let m = b;
        for (let j = 0; j < b; j++) m += clue[j];
        if (m <= i) best = b;
      }
      return best;
    }),
  };
}

function lineDP(ctx: Ctx, L: Line): void {
  const n = L.cells.length;
  const S = L.S;
  const grid = ctx.grid;
  let same = L.hasSnap;
  for (let i = 0; i < n; i++) {
    const v = grid[L.cells[i]];
    if (same && L.snap[i] !== v) same = false;
    L.snap[i] = v;
  }
  if (same) return;
  L.hasSnap = true;
  L.countsOk = false;
  // O(n*k) placement DP over ready states (position i, blocks placed b):
  // R/CR forward reachability/counts, B/CB backward. A ready state means
  // the first b blocks fit in [0,i) and cell i-1 is empty (or i is 0).
  const k = L.clue.length;
  const W1 = k + 1;
  const snap = L.snap;
  const prefBad = L.prefBad;
  prefBad[0] = 0;
  for (let i = 0; i < n; i++) prefBad[i + 1] = prefBad[i] + (snap[i] === 2 ? 1 : 0);
  const R = L.R;
  const B = L.B;
  R.fill(0);
  B.fill(0);
  R[0] = 1;
  for (let i = 0; i <= n; i++) {
    const base = i * W1;
    for (let b = L.bLo[i]; b <= L.bHi[i]; b++) {
      if (!R[base + b]) continue;
      if (i < n && snap[i] !== 1) R[base + W1 + b] = 1;
      if (b < k && i >= L.lo[b] && i <= L.hi[b]) {
        const len = L.clue[b];
        const e = i + len;
        if (e <= n && prefBad[e] - prefBad[i] === 0) {
          if (e === n) R[n * W1 + b + 1] = 1;
          else if (snap[e] !== 1) R[(e + 1) * W1 + b + 1] = 1;
        }
      }
    }
  }
  B[n * W1 + k] = 1;
  for (let i = n; i >= 0; i--) {
    const base = i * W1;
    for (let b = L.bHi[i]; b >= L.bLo[i]; b--) {
      if (i === n && b === k) continue;
      let ok = 0;
      if (i < n && snap[i] !== 1 && B[base + W1 + b]) ok = 1;
      if (!ok && b < k && i >= L.lo[b] && i <= L.hi[b]) {
        const len = L.clue[b];
        const e = i + len;
        if (e <= n && prefBad[e] - prefBad[i] === 0) {
          if (e === n) { if (B[n * W1 + b + 1]) ok = 1; }
          else if (snap[e] !== 1 && B[(e + 1) * W1 + b + 1]) ok = 1;
        }
      }
      B[base + b] = ok;
    }
  }
  L.ok = B[0] === 1;
  const diff = L.diff;
  diff.fill(0);
  for (let b = 0; b < k; b++) {
    const len = L.clue[b];
    for (let sPos = L.lo[b]; sPos <= L.hi[b]; sPos++) {
      if (!R[sPos * W1 + b]) continue;
      const e = sPos + len;
      if (prefBad[e] - prefBad[sPos] !== 0) continue;
      const tailOk = e === n ? B[n * W1 + b + 1] : snap[e] !== 1 && B[(e + 1) * W1 + b + 1];
      if (!tailOk) continue;
      diff[sPos]++;
      diff[e]--;
    }
  }
  let cover = 0;
  for (let i = 0; i < n; i++) {
    cover += diff[i];
    L.canFill[i] = cover > 0 ? 1 : 0;
    let canE = 0;
    if (snap[i] !== 1) {
      const base = i * W1;
      for (let b = L.bLo[i]; b <= Math.min(k, L.bHi[i] + 1); b++) {
        if (R[base + b] && B[base + W1 + b]) { canE = 1; break; }
        if (b > 0) {
          const len = L.clue[b - 1];
          const sPos = i - len;
          if (
            sPos >= L.lo[b - 1] &&
            sPos <= L.hi[b - 1] &&
            R[sPos * W1 + b - 1] &&
            prefBad[i] - prefBad[sPos] === 0 &&
            B[base + W1 + b]
          ) { canE = 1; break; }
        }
      }
    }
    L.canEmpty[i] = canE;
  }
}

function lineCounts(ctx: Ctx, L: Line): void {
  lineDP(ctx, L);
  if (L.countsOk) return;
  L.countsOk = true;
  const n = L.cells.length;
  const k = L.clue.length;
  const W1 = k + 1;
  const snap = L.snap;
  const prefBad = L.prefBad;
  const R = L.R;
  const B = L.B;
  const CR = L.CR;
  const CB = L.CB;
  CR.fill(0);
  CB.fill(0);
  CR[0] = 1;
  for (let i = 0; i <= n; i++) {
    const base = i * W1;
    for (let b = L.bLo[i]; b <= L.bHi[i]; b++) {
      if (!R[base + b]) continue;
      const c = CR[base + b];
      if (i < n && snap[i] !== 1) CR[base + W1 + b] += c;
      if (b < k && i >= L.lo[b] && i <= L.hi[b]) {
        const len = L.clue[b];
        const e = i + len;
        if (e <= n && prefBad[e] - prefBad[i] === 0) {
          if (e === n) CR[n * W1 + b + 1] += c;
          else if (snap[e] !== 1) CR[(e + 1) * W1 + b + 1] += c;
        }
      }
    }
  }
  CB[n * W1 + k] = 1;
  for (let i = n; i >= 0; i--) {
    const base = i * W1;
    for (let b = L.bHi[i]; b >= L.bLo[i]; b--) {
      if (i === n && b === k) continue;
      if (!B[base + b]) continue;
      let cnt = 0;
      if (i < n && snap[i] !== 1) cnt += CB[base + W1 + b];
      if (b < k && i >= L.lo[b] && i <= L.hi[b]) {
        const len = L.clue[b];
        const e = i + len;
        if (e <= n && prefBad[e] - prefBad[i] === 0) {
          if (e === n) cnt += CB[n * W1 + b + 1];
          else if (snap[e] !== 1) cnt += CB[(e + 1) * W1 + b + 1];
        }
      }
      CB[base + b] = cnt;
    }
  }
  L.total = CB[0];
  const fdiff = L.fdiff;
  fdiff.fill(0);
  for (let b = 0; b < k; b++) {
    const len = L.clue[b];
    for (let sPos = L.lo[b]; sPos <= L.hi[b]; sPos++) {
      if (!R[sPos * W1 + b]) continue;
      const e = sPos + len;
      if (prefBad[e] - prefBad[sPos] !== 0) continue;
      let tail = 0;
      if (e === n) tail = CB[n * W1 + b + 1];
      else if (snap[e] !== 1) tail = CB[(e + 1) * W1 + b + 1];
      if (tail === 0) continue;
      const w = CR[sPos * W1 + b] * tail;
      fdiff[sPos] += w;
      fdiff[e] -= w;
    }
  }
  let fcover = 0;
  for (let i = 0; i < n; i++) {
    fcover += fdiff[i];
    L.fillCnt[i] = L.canFill[i] ? Math.max(fcover, 1) : 0;
    let ec = 0;
    if (snap[i] !== 1) {
      const base = i * W1;
      for (let b = L.bLo[i]; b <= Math.min(k, L.bHi[i] + 1); b++) {
        if (R[base + b] && B[base + W1 + b]) ec += CR[base + b] * CB[base + W1 + b];
        if (b > 0) {
          const len = L.clue[b - 1];
          const sPos = i - len;
          if (
            sPos >= L.lo[b - 1] &&
            sPos <= L.hi[b - 1] &&
            R[sPos * W1 + b - 1] &&
            prefBad[i] - prefBad[sPos] === 0 &&
            B[base + W1 + b]
          ) ec += CR[sPos * W1 + b - 1] * CB[base + W1 + b];
        }
      }
    }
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
  ctx.cellTag[idx] = ctx.curDepth;
  ctx.trail.push(idx);
  ctx.unknowns--;
  ctx.lines[ctx.rowOf[idx]].unknowns--;
  ctx.lines[ctx.colOf[idx]].unknowns--;
  enqueue(ctx, ctx.rowOf[idx]);
  enqueue(ctx, ctx.colOf[idx]);
}

function undo(ctx: Ctx, mark: number): void {
  while (ctx.trail.length > mark) {
    const idx = ctx.trail.pop() as number;
    ctx.grid[idx] = 0;
    ctx.cellTag[idx] = -1;
    ctx.unknowns++;
    ctx.lines[ctx.rowOf[idx]].unknowns++;
    ctx.lines[ctx.colOf[idx]].unknowns++;
  }
  ctx.queue.length = 0;
  ctx.inq.fill(0);
}

function propagate(ctx: Ctx): boolean {
  const q = ctx.queue;
  let head = 0;
  while (head < q.length) {
    const lid = q[head++];
    ctx.inq[lid] = 0;
    const L = ctx.lines[lid];
    lineDP(ctx, L);
    if (!L.ok) {
      ctx.lastConflictLine = lid;
      q.length = 0;
      ctx.inq.fill(0);
      return false;
    }
    const n = L.cells.length;
    for (let i = 0; i < n; i++) {
      const idx = L.cells[i];
      if (ctx.grid[idx] !== 0) continue;
      if (!L.canFill[i]) setCell(ctx, idx, 2);
      else if (!L.canEmpty[i]) setCell(ctx, idx, 1);
    }
  }
  q.length = 0;
  return true;
}

function clampB(x: number): number {
  return x > 25 ? 25 : x < -25 ? -25 : x;
}

const wtsBuf = new Float64Array(256);

function lineMarginals(ctx: Ctx, L: Line, msg: Float64Array, out: Float64Array): void {
  const n = L.cells.length;
  const S = L.S;
  const grid = ctx.grid;
  const fwd = L.fwd;
  const bwd = L.bwd;
  for (let i = 0; i < n; i++) {
    const idx = L.cells[i];
    wtsBuf[i] = grid[idx] === 0 ? Math.exp(clampB(msg[idx])) : 1;
  }
  fwd.fill(0);
  bwd.fill(0);
  fwd[0] = 1;
  for (let i = 0; i < n; i++) {
    const idx = L.cells[i];
    const v = grid[idx];
    const w = wtsBuf[i];
    const base = i * S;
    const nb = base + S;
    let sum = 0;
    for (let s = 0; s < S; s++) {
      const c = fwd[base + s];
      if (c === 0) continue;
      if (v !== 2) {
        const t = L.fillNext[s];
        if (t >= 0) fwd[nb + t] += c * w;
      }
      if (v !== 1) {
        const t = L.emptyNext[s];
        if (t >= 0) fwd[nb + t] += c;
      }
    }
    for (let s = 0; s < S; s++) sum += fwd[nb + s];
    if (sum > 0) {
      const inv = 1 / sum;
      for (let s = 0; s < S; s++) fwd[nb + s] *= inv;
    }
  }
  for (let s = 0; s < S; s++) bwd[n * S + s] = L.accept[s];
  for (let i = n - 1; i >= 0; i--) {
    const idx = L.cells[i];
    const v = grid[idx];
    const w = wtsBuf[i];
    const base = i * S;
    const nb = base + S;
    let sum = 0;
    for (let s = 0; s < S; s++) {
      let acc = 0;
      if (v !== 2) {
        const t = L.fillNext[s];
        if (t >= 0) acc += w * bwd[nb + t];
      }
      if (v !== 1) {
        const t = L.emptyNext[s];
        if (t >= 0) acc += bwd[nb + t];
      }
      bwd[base + s] = acc;
      sum += acc;
    }
    if (sum > 0) {
      const inv = 1 / sum;
      for (let s = 0; s < S; s++) bwd[base + s] *= inv;
    }
  }
  for (let i = 0; i < n; i++) {
    const idx = L.cells[i];
    const v = grid[idx];
    if (v === 1) { out[i] = 1; continue; }
    if (v === 2) { out[i] = 0; continue; }
    const w = wtsBuf[i];
    const base = i * S;
    const nb = base + S;
    let fc = 0;
    let ec = 0;
    for (let s = 0; s < S; s++) {
      const c = fwd[base + s];
      if (c === 0) continue;
      const tf = L.fillNext[s];
      if (tf >= 0) fc += c * w * bwd[nb + tf];
      const te = L.emptyNext[s];
      if (te >= 0) ec += c * bwd[nb + te];
    }
    const tot = fc + ec;
    out[i] = tot > 0 ? fc / tot : 0.5;
  }
}

function lineHasUnknown(ctx: Ctx, L: Line): boolean {
  for (let i = 0; i < L.cells.length; i++) {
    if (ctx.grid[L.cells[i]] === 0) return true;
  }
  return false;
}

function bpRounds(ctx: Ctx, rounds: number, alpha: number, reinforce = 0, eps = 3e-5): void {
  const marg = new Float64Array(Math.max(ctx.W, ctx.H));
  for (let r = 0; r < rounds; r++) {
    let maxDelta = 0;
    // Rows: extrinsic from columns (cMsg) -> new rMsg.
    for (let lid = 0; lid < ctx.H; lid++) {
      const L = ctx.lines[lid];
      if (!lineHasUnknown(ctx, L)) continue;
      lineMarginals(ctx, L, ctx.cMsg, marg);
      for (let i = 0; i < L.cells.length; i++) {
        const idx = L.cells[i];
        if (ctx.grid[idx] !== 0) continue;
        const p = Math.min(1 - 1e-12, Math.max(1e-12, marg[i]));
        const target = Math.log(p / (1 - p)) - ctx.cMsg[idx];
        const nv = clampB(ctx.rMsg[idx] + alpha * (target - ctx.rMsg[idx]));
        maxDelta = Math.max(maxDelta, Math.abs(nv - ctx.rMsg[idx]));
        ctx.rMsg[idx] = nv;
      }
    }
    for (let lid = ctx.H; lid < ctx.lines.length; lid++) {
      const L = ctx.lines[lid];
      if (!lineHasUnknown(ctx, L)) continue;
      lineMarginals(ctx, L, ctx.rMsg, marg);
      for (let i = 0; i < L.cells.length; i++) {
        const idx = L.cells[i];
        if (ctx.grid[idx] !== 0) continue;
        const p = Math.min(1 - 1e-12, Math.max(1e-12, marg[i]));
        const target = Math.log(p / (1 - p)) - ctx.rMsg[idx];
        const nv = clampB(ctx.cMsg[idx] + alpha * (target - ctx.cMsg[idx]));
        maxDelta = Math.max(maxDelta, Math.abs(nv - ctx.cMsg[idx]));
        ctx.cMsg[idx] = nv;
      }
    }
    if (reinforce > 0) {
      for (let idx = 0; idx < ctx.grid.length; idx++) {
        if (ctx.grid[idx] !== 0) continue;
        const b = ctx.rMsg[idx] + ctx.cMsg[idx];
        const push = reinforce * Math.tanh(b * 0.5);
        ctx.rMsg[idx] = clampB(ctx.rMsg[idx] + push * 0.5);
        ctx.cMsg[idx] = clampB(ctx.cMsg[idx] + push * 0.5);
      }
    }
    if (r >= 2 && maxDelta < eps && reinforce === 0) break;
  }
  for (let idx = 0; idx < ctx.grid.length; idx++) {
    ctx.belief[idx] = ctx.rMsg[idx] + ctx.cMsg[idx];
  }
}

function fixConfident(ctx: Ctx, theta: number): boolean {
  const batch: number[] = [];
  for (let idx = 0; idx < ctx.grid.length; idx++) {
    if (ctx.grid[idx] !== 0) continue;
    if (Math.abs(ctx.belief[idx]) > theta) batch.push(idx);
  }
  if (batch.length === 0) return true;
  const mark = ctx.trail.length;
  for (const idx of batch) {
    if (ctx.grid[idx] === 0) setCell(ctx, idx, ctx.belief[idx] > 0 ? 1 : 2);
  }
  if (propagate(ctx)) return true;
  undo(ctx, mark);
  batch.sort((a, b) => Math.abs(ctx.belief[b]) - Math.abs(ctx.belief[a]) || a - b);
  for (const idx of batch) {
    if (ctx.grid[idx] !== 0) continue;
    const m = ctx.trail.length;
    const v = ctx.belief[idx] > 0 ? 1 : 2;
    setCell(ctx, idx, v);
    if (!propagate(ctx)) {
      undo(ctx, m);
      setCell(ctx, idx, v === 1 ? 2 : 1);
      if (!propagate(ctx)) return false;
    }
  }
  return true;
}

function probeAll(ctx: Ctx, budget: { n: number }): boolean {
  for (let round = 0; round < 64; round++) {
    if (ctx.unknowns === 0) return true;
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

function makeFrame(ctx: Ctx): Frame {
  let bestLine: Line | null = null;
  let bestId = -1;
  for (let lid = 0; lid < ctx.lines.length; lid++) {
    const L = ctx.lines[lid];
    if (L.unknowns === 0) continue;
    lineCounts(ctx, L);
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
  let bestScore = -1;
  for (let i = 0; i < L.cells.length; i++) {
    const idx = L.cells[i];
    if (ctx.grid[idx] !== 0) continue;
    // Most uncertain cell by belief, tie-broken by DP balance.
    const p = 1 / (1 + Math.exp(-ctx.belief[idx]));
    const score = Math.min(p, 1 - p) * 1e9 + Math.min(L.fillCnt[i], L.emptyCnt[i]);
    if (score > bestScore) {
      bestScore = score;
      bestPos = i;
    }
  }
  const cell = L.cells[bestPos];
  const vals: [number, number] = ctx.belief[cell] >= 0 ? [1, 2] : [2, 1];
  return { cell, vals, vi: 0, mark: ctx.trail.length };
}

function search(ctx: Ctx, budget: { n: number }, guided: boolean): number {
  if (ctx.unknowns === 0) return validate(ctx) ? 1 : 0;
  const stack: Frame[] = [guided ? makeGuidedFrame(ctx) : makeFrame(ctx)];
  let pushes = 0;
  let tailCooldown = 0;
  while (stack.length > 0) {
    if (budget.n-- <= 0) return -1;
    const f = stack[stack.length - 1];
    if (f.vi >= 2) {
      undo(ctx, f.mark);
      stack.pop();
      continue;
    }
    if (f.vi > 0) undo(ctx, f.mark);
    f.mark = ctx.trail.length;
    ctx.curDepth = stack.length - 1;
    setCell(ctx, f.cell, f.vals[f.vi]);
    f.vi++;
    if (!propagate(ctx)) {
      // Conflict-directed backjumping.
      const L = ctx.lines[ctx.lastConflictLine];
      let cd = -1;
      if (L) {
        for (const idx of L.cells) {
          if (ctx.grid[idx] !== 0 && ctx.cellTag[idx] > cd) cd = ctx.cellTag[idx];
        }
      }
      while (stack.length - 1 > cd && stack.length > 0) {
        const pf = stack.pop() as Frame;
        undo(ctx, pf.mark);
      }
      continue;
    }
    if (true) {
      if (ctx.unknowns === 0) {
        if (validate(ctx)) return 1;
      } else {
        pushes++;
        if (guided && ctx.unknowns <= 350 && pushes >= tailCooldown) {
          tailCooldown = pushes + 250;
          const region = new Set<number>();
          for (let idx = 0; idx < ctx.grid.length; idx++) {
            if (ctx.grid[idx] === 0) region.add(idx);
          }
          const tb = { n: 500 };
          const tres = searchRows(ctx, tb, region);
          budget.n -= (500 - tb.n) * 5;
          if (tres === 1) return 1;
          if (tres === 0) {
            const L = ctx.lines[ctx.lastConflictLine];
            let cd = -1;
            if (L) {
              for (const idx of L.cells) {
                if (ctx.grid[idx] !== 0 && ctx.cellTag[idx] > cd) cd = ctx.cellTag[idx];
              }
            }
            while (stack.length - 1 > cd && stack.length > 0) {
              const pf = stack.pop() as Frame;
              undo(ctx, pf.mark);
            }
            continue;
          }
        }
        if (guided && pushes % 400 === 0) bpRounds(ctx, 10, 0.7, 0, 1e-3);
        stack.push(guided ? makeGuidedFrame(ctx) : makeFrame(ctx));
      }
    }
  }
  return 0;
}

function makeGuidedFrame(ctx: Ctx): Frame {
  let bestIdx = -1;
  let bestScore = -1;
  for (let idx = 0; idx < ctx.grid.length; idx++) {
    if (ctx.grid[idx] !== 0) continue;
    const mu = Math.min(ctx.lines[ctx.rowOf[idx]].unknowns, ctx.lines[ctx.colOf[idx]].unknowns);
    const sc = Math.abs(ctx.belief[idx] + ctx.jitter[idx]) / (1 + mu / 6);
    if (sc > bestScore) {
      bestScore = sc;
      bestIdx = idx;
    }
  }
  const vals: [number, number] = ctx.belief[bestIdx] + ctx.jitter[bestIdx] >= 0 ? [1, 2] : [2, 1];
  return { cell: bestIdx, vals, vi: 0, mark: ctx.trail.length };
}

function enumPlacements(ctx: Ctx, L: Line, dpWeight = false, colP: Float64Array | null = null): Uint8Array[] {
  lineDP(ctx, L);
  if (dpWeight) lineCounts(ctx, L);
  const n = L.cells.length;
  const k = L.clue.length;
  const W1 = k + 1;
  const snap = L.snap;
  const prefBad = L.prefBad;
  const B = L.B;
  const out: { mask: Uint8Array; w: number }[] = [];
  const mask = new Uint8Array(n);
  const rec = (i: number, b: number): void => {
    if (i === n) {
      if (b === k) {
        let w = 0;
        for (let j = 0; j < n; j++) {
          if (colP !== null) {
            const idx = L.cells[j];
            const p = Math.min(1 - 1e-6, Math.max(1e-6, colP[idx]));
            w += mask[j] ? Math.log(p) + ctx.jitter[idx] : Math.log(1 - p) - ctx.jitter[idx];
          } else if (dpWeight) {
            const tot = L.total + 1;
            w += mask[j] ? Math.log((L.fillCnt[j] + 0.5) / tot) : Math.log((L.emptyCnt[j] + 0.5) / tot);
          } else {
            const bel = ctx.belief[L.cells[j]];
            w += mask[j] ? -Math.log1p(Math.exp(-bel)) : -Math.log1p(Math.exp(bel));
          }
        }
        out.push({ mask: new Uint8Array(mask), w });
      }
      return;
    }
    if (b < k && i >= L.lo[b] && i <= L.hi[b]) {
      const len = L.clue[b];
      const e = i + len;
      if (e <= n && prefBad[e] - prefBad[i] === 0) {
        const tailOk = e === n ? b + 1 === k : snap[e] !== 1 && B[(e + 1) * W1 + b + 1] === 1;
        if (tailOk) {
          for (let j = i; j < e; j++) mask[j] = 1;
          if (e === n) rec(n, b + 1);
          else rec(e + 1, b + 1);
          for (let j = i; j < e; j++) mask[j] = 0;
        }
      }
    }
    if (snap[i] !== 1 && B[(i + 1) * W1 + b] === 1) {
      mask[i] = 0;
      rec(i + 1, b);
    }
  };
  rec(0, 0);
  out.sort((a, b2) => b2.w - a.w);
  return out.map((o) => o.mask);
}

interface PFrame {
  lineId: number; // >=0 placement frame; -1 cell frame
  placements: Uint8Array[] | null;
  cell: number;
  vals: [number, number];
  vi: number;
  mark: number;
}

function makePlaceFrame(ctx: Ctx): PFrame {
  let bestLine: Line | null = null;
  let bestId = -1;
  for (let lid = 0; lid < ctx.lines.length; lid++) {
    const L = ctx.lines[lid];
    if (L.unknowns === 0) continue;
    lineCounts(ctx, L);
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
  if (L.total <= 96) {
    return { lineId: bestId, placements: enumPlacements(ctx, L), cell: -1, vals: [1, 2], vi: 0, mark: ctx.trail.length };
  }
  // Too many placements: branch on the most balanced cell of this line.
  let bestPos = -1;
  let bestScore = -1;
  for (let i = 0; i < L.cells.length; i++) {
    const idx = L.cells[i];
    if (ctx.grid[idx] !== 0) continue;
    const p = 1 / (1 + Math.exp(-ctx.belief[idx]));
    const score = Math.min(p, 1 - p) * 1e9 + Math.min(L.fillCnt[i], L.emptyCnt[i]);
    if (score > bestScore) {
      bestScore = score;
      bestPos = i;
    }
  }
  const cell = L.cells[bestPos];
  const vals: [number, number] = ctx.belief[cell] >= 0 ? [1, 2] : [2, 1];
  return { lineId: -1, placements: null, cell, vals, vi: 0, mark: ctx.trail.length };
}

function resetBounds(ctx: Ctx): void {
  for (const L of ctx.lines) {
    const n = L.cells.length;
    for (let b = 0; b < L.clue.length; b++) {
      let mLo = b;
      for (let j = 0; j < b; j++) mLo += L.clue[j];
      L.lo[b] = mLo;
      let mHi = n - (L.clue.length - b - 1);
      for (let j = b; j < L.clue.length; j++) mHi -= L.clue[j];
      L.hi[b] = mHi;
    }
    L.hasSnap = false;
    L.countsOk = false;
  }
}

function snapshotBounds(ctx: Ctx): { lo: Int32Array[]; hi: Int32Array[] } {
  return {
    lo: ctx.lines.map((L) => new Int32Array(L.lo)),
    hi: ctx.lines.map((L) => new Int32Array(L.hi)),
  };
}

function restoreBounds(ctx: Ctx, snap: { lo: Int32Array[]; hi: Int32Array[] }): void {
  for (let lid = 0; lid < ctx.lines.length; lid++) {
    const L = ctx.lines[lid];
    L.lo.set(snap.lo[lid]);
    L.hi.set(snap.hi[lid]);
    L.hasSnap = false;
    L.countsOk = false;
  }
}

function validate(ctx: Ctx): boolean {
  for (const L of ctx.lines) {
    lineDP(ctx, L);
    if (!L.ok) return false;
  }
  return true;
}

function mulberry32(a: number): () => number {
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function probeCell(ctx: Ctx, idx: number, maxLines = 48): { f: Map<number, number> | null; e: Map<number, number> | null } {
  const sides: (Map<number, number> | null)[] = [];
  for (const val of [1, 2]) {
    const mark = ctx.trail.length;
    setCell(ctx, idx, val);
    const ok = propagate(ctx, false, maxLines);
    if (ok) {
      const m = new Map<number, number>();
      for (let t = mark; t < ctx.trail.length; t++) m.set(ctx.trail[t], ctx.grid[ctx.trail[t]]);
      sides.push(m);
    } else {
      sides.push(null);
    }
    undo(ctx, mark);
  }
  return { f: sides[0], e: sides[1] };
}

function probeFixpoint(ctx: Ctx, budget: { n: number }): { ok: boolean; branchCell: number; branchVals: [number, number]; conflictCell: number } {
  let branchCell = -1;
  let branchScore = -1;
  let branchVals: [number, number] = [1, 2];
  for (let round = 0; round < 32; round++) {
    if (ctx.unknowns === 0) return { ok: true, branchCell, branchVals, conflictCell: -1 };
    const cand: number[] = [];
    for (let idx = 0; idx < ctx.grid.length; idx++) {
      if (ctx.grid[idx] !== 0) continue;
      const mu = Math.min(ctx.lines[ctx.rowOf[idx]].unknowns, ctx.lines[ctx.colOf[idx]].unknowns);
      if (mu <= 24 || ctx.unknowns <= 300) cand.push(idx);
    }
    cand.sort((a, b) => {
      const sa = ctx.lines[ctx.rowOf[a]].unknowns + ctx.lines[ctx.colOf[a]].unknowns;
      const sb = ctx.lines[ctx.rowOf[b]].unknowns + ctx.lines[ctx.colOf[b]].unknowns;
      return sa - sb || Math.abs(ctx.belief[b]) - Math.abs(ctx.belief[a]) || a - b;
    });
    let changed = false;
    for (const idx of cand) {
      if (ctx.unknowns === 0) return { ok: true, branchCell, branchVals, conflictCell: -1 };
      if (ctx.grid[idx] !== 0) continue;
      if (budget.n-- <= 0) return { ok: true, branchCell, branchVals, conflictCell: -1 };
      const { f, e } = probeCell(ctx, idx);
      if (f === null && e === null) return { ok: false, branchCell, branchVals, conflictCell: idx };
      if (f === null) {
        setCell(ctx, idx, 2);
        if (!propagate(ctx)) return { ok: false, branchCell, branchVals, conflictCell: idx };
        changed = true;
      } else if (e === null) {
        setCell(ctx, idx, 1);
        if (!propagate(ctx)) return { ok: false, branchCell, branchVals, conflictCell: idx };
        changed = true;
      } else {
        const impact = Math.min(f.size, e.size) * 1000 + f.size + e.size;
        if (impact > branchScore) {
          branchScore = impact;
          branchCell = idx;
          branchVals = ctx.belief[idx] >= 0 ? [1, 2] : [2, 1];
        }
        let applied = false;
        for (const [c, v] of f) {
          if (e.get(c) === v && ctx.grid[c] === 0) {
            setCell(ctx, c, v);
            applied = true;
          }
        }
        if (applied) {
          if (!propagate(ctx)) return { ok: false, branchCell, branchVals, conflictCell: idx };
          changed = true;
        }
      }
    }
    if (!changed) break;
  }
  return { ok: true, branchCell, branchVals, conflictCell: -1 };
}

function searchProbe(ctx: Ctx, nodeBudget: { n: number }, probePerNode: number, region: Set<number> | null = null): number {
  interface PF { cell: number; vals: [number, number]; vi: number; mark: number }
  const root = probeFixpoint(ctx, { n: probePerNode * 4 });
  if (!root.ok) {
    ctx.lastConflict = root.conflictCell;
    return 0;
  }
  if (ctx.unknowns === 0) return validate(ctx) ? 1 : 0;
  const makePF = (pf: { branchCell: number; branchVals: [number, number] }): PF => {
    let cell = pf.branchCell;
    let vals = pf.branchVals;
    if (region !== null) {
      // Branch only inside the repair region.
      let bestScore = -1;
      cell = -1;
      for (const idx of region) {
        if (ctx.grid[idx] !== 0) continue;
        const mu = Math.min(ctx.lines[ctx.rowOf[idx]].unknowns, ctx.lines[ctx.colOf[idx]].unknowns);
        const sc = Math.abs(ctx.belief[idx]) / (1 + mu / 6);
        if (sc > bestScore) {
          bestScore = sc;
          cell = idx;
        }
      }
      if (cell < 0) {
        const gf = makeGuidedFrame(ctx);
        cell = gf.cell;
        vals = gf.vals;
      } else {
        vals = ctx.belief[cell] >= 0 ? [1, 2] : [2, 1];
      }
    } else if (cell < 0 || ctx.grid[cell] !== 0) {
      const gf = makeGuidedFrame(ctx);
      cell = gf.cell;
      vals = gf.vals;
    }
    return { cell, vals, vi: 0, mark: ctx.trail.length };
  };
  const stack: PF[] = [makePF(root)];
  while (stack.length > 0) {
    if (nodeBudget.n-- <= 0) return -1;
    const f = stack[stack.length - 1];
    if (f.vi >= 2) {
      undo(ctx, f.mark);
      stack.pop();
      continue;
    }
    if (f.vi > 0) undo(ctx, f.mark);
    f.mark = ctx.trail.length;
    ctx.curDepth = stack.length - 1;
    setCell(ctx, f.cell, f.vals[f.vi]);
    f.vi++;
    if (!propagate(ctx)) {
      // Conflict-directed backjumping.
      const L = ctx.lines[ctx.lastConflictLine];
      let cd = -1;
      if (L) {
        for (const idx of L.cells) {
          if (ctx.grid[idx] !== 0 && ctx.cellTag[idx] > cd) cd = ctx.cellTag[idx];
        }
      }
      while (stack.length - 1 > cd && stack.length > 0) {
        const pf = stack.pop() as Frame;
        undo(ctx, pf.mark);
      }
      continue;
    }
    if (true) {
      if (ctx.unknowns === 0) {
        if (validate(ctx)) return 1;
        continue;
      }
      // Probe at shallow depth and periodically; plain branching between.
      if (stack.length <= 4 || stack.length % 6 === 0) {
        const pf = probeFixpoint(ctx, { n: probePerNode });
        if (!pf.ok) {
          ctx.lastConflict = pf.conflictCell;
          continue;
        }
        if (ctx.unknowns === 0) {
          if (validate(ctx)) return 1;
          continue;
        }
        stack.push(makePF(pf));
      } else {
        stack.push(makePF({ branchCell: -1, branchVals: [1, 2] }));
      }
    }
  }
  return 0;
}

function decimate3(ctx: Ctx, maxRounds: number, alpha: number): { status: string; checkpoints: number[]; cpGrids: { u: number; grid: Int8Array }[] } {
  const checkpoints: number[] = [ctx.trail.length];
  const cpGrids: { u: number; grid: Int8Array }[] = [];
  const cpTargets = [3100, 2300, 1500];
  let cpNext = 0;
  for (let round = 0; round < maxRounds; round++) {
    if (ctx.unknowns === 0) return { status: validate(ctx) ? 'solved' : 'inconsistent', checkpoints, cpGrids };
    if (ctx.unknowns <= 400) return { status: 'stuck', checkpoints, cpGrids };
    bpRounds(ctx, 8, alpha, 0, 1e-3);
    const cand: number[] = [];
    for (let idx = 0; idx < ctx.grid.length; idx++) {
      if (ctx.grid[idx] === 0) cand.push(idx);
    }
    cand.sort((a, b) => Math.abs(ctx.belief[b]) - Math.abs(ctx.belief[a]) || a - b);
    const probeTop = cand.slice(0, 28);
    const beliefFixes: number[] = [];
    for (const idx of probeTop) {
      if (ctx.grid[idx] !== 0) continue;
      const { f, e } = probeCell(ctx, idx);
      if (f === null && e === null) return { status: 'inconsistent', checkpoints, cpGrids };
      if (f === null) {
        setCell(ctx, idx, 2);
        if (!propagate(ctx)) return { status: 'inconsistent', checkpoints, cpGrids };
      } else if (e === null) {
        setCell(ctx, idx, 1);
        if (!propagate(ctx)) return { status: 'inconsistent', checkpoints, cpGrids };
      } else {
        beliefFixes.push(idx);
      }
    }
    let fixed = 0;
    for (const idx of beliefFixes) {
      if (fixed >= 14) break;
      if (ctx.grid[idx] !== 0) continue;
      const mark = ctx.trail.length;
      const v = ctx.belief[idx] >= 0 ? 1 : 2;
      setCell(ctx, idx, v);
      if (!propagate(ctx)) {
        undo(ctx, mark);
        setCell(ctx, idx, v === 1 ? 2 : 1);
        if (!propagate(ctx)) {
          undo(ctx, mark);
          return { status: 'inconsistent', checkpoints, cpGrids };
        }
      }
      fixed++;
    }
    checkpoints.push(ctx.trail.length);
    while (cpNext < cpTargets.length && ctx.unknowns <= cpTargets[cpNext]) {
      cpGrids.push({ u: ctx.unknowns, grid: new Int8Array(ctx.grid) });
      cpNext++;
    }
  }
  return { status: 'stuck', checkpoints, cpGrids };
}

function decimateSolve(ctx: Ctx, nodeBudgetTotal: { n: number }, workCap = 100000000): number {
  const cleanMark = ctx.trail.length;
  const attempts: { seed: number; jitter: number; alpha: number; batch: number }[] = [
    { seed: 0, jitter: 0, alpha: 0.7, batch: 25 },
    { seed: 111, jitter: 0.6, alpha: 0.7, batch: 25 },
    { seed: 222, jitter: 0.6, alpha: 0.5, batch: 15 },
    { seed: 333, jitter: 1.2, alpha: 0.6, batch: 15 },
    { seed: 444, jitter: 0.3, alpha: 0.85, batch: 10 },
  ];
  let attCount = 0;
  const nodeInit = nodeBudgetTotal.n;
  const spent = (): number => attCount * 12000 + (nodeInit - nodeBudgetTotal.n) * 5;
  for (const att of attempts) {
    if (attCount >= 2) break;
    if (spent() > workCap) break;
    attCount++;
    undo(ctx, cleanMark);
    const rng = mulberry32(att.seed * 7919 + ctx.W * 131 + ctx.H);
    for (let idx = 0; idx < ctx.grid.length; idx++) {
      ctx.rMsg[idx] = (rng() * 2 - 1) * att.jitter;
      ctx.cMsg[idx] = (rng() * 2 - 1) * att.jitter;
    }
    const { status, checkpoints } = decimate3(ctx, 600, att.alpha);
    if (STAT) console.error(`[stat] dec2 att seed=${att.seed} status=${status} unknowns=${ctx.unknowns}`);
    if (status === 'solved') return 1;
    const backs: [number, number, number][] = [[0, 300, 80], [3, 300, 80], [6, 300, 80], [10, 2500, 90], [16, 2500, 90]];
    for (const [back, cap, ppn] of backs) {
      const ci = Math.max(0, checkpoints.length - 1 - back);
      undo(ctx, checkpoints[ci]);
      const backBudget = { n: Math.min(nodeBudgetTotal.n, cap) };
      const res = searchProbe(ctx, backBudget, ppn);
      nodeBudgetTotal.n -= Math.min(nodeBudgetTotal.n, cap) - backBudget.n;
      if (STAT) console.error(`[stat] dec2 att=${att.seed} back=${back} res=${res} budgetLeft=${nodeBudgetTotal.n} unknowns=${ctx.unknowns}`);
      if (res === 1) return 1;
      if (nodeBudgetTotal.n <= 0) break;
      if (spent() > workCap) break;
      if (ci === 0) break;
    }
    if (nodeBudgetTotal.n <= 0) break;
  }
  undo(ctx, cleanMark);
  return 0;
}

function rebuildFromGrid(ctx: Ctx, snap: Int8Array): boolean {
  ctx.grid.set(snap);
  ctx.cellTag.fill(-1);
  ctx.trail.length = 0;
  ctx.unknowns = 0;
  for (const L of ctx.lines) L.unknowns = L.cells.length;
  for (let idx = 0; idx < ctx.grid.length; idx++) {
    if (ctx.grid[idx] !== 0) {
      ctx.trail.push(idx);
      ctx.lines[ctx.rowOf[idx]].unknowns--;
      ctx.lines[ctx.colOf[idx]].unknowns--;
    } else {
      ctx.unknowns++;
    }
  }
  ctx.queue.length = 0;
  ctx.inq.fill(0);
  for (let lid = 0; lid < ctx.lines.length; lid++) enqueue(ctx, lid);
  return propagate(ctx);
}

function probeRegion(ctx: Ctx, region: Set<number>, budget: { n: number }): { ok: boolean; conflictCell: number; branchCell: number; branchVals: [number, number] } {
  let branchCell = -1;
  let branchScore = -1;
  let branchVals: [number, number] = [1, 2];
  for (let round = 0; round < 24; round++) {
    const cand: number[] = [];
    for (const idx of region) {
      if (ctx.grid[idx] === 0) cand.push(idx);
    }
    if (cand.length === 0) return { ok: true, conflictCell: -1, branchCell, branchVals };
    cand.sort((a, b) => {
      const sa = ctx.lines[ctx.rowOf[a]].unknowns + ctx.lines[ctx.colOf[a]].unknowns;
      const sb = ctx.lines[ctx.rowOf[b]].unknowns + ctx.lines[ctx.colOf[b]].unknowns;
      return sa - sb || a - b;
    });
    let changed = false;
    for (const idx of cand) {
      if (ctx.grid[idx] !== 0) continue;
      if (budget.n-- <= 0) return { ok: true, conflictCell: -1, branchCell, branchVals };
      const { f, e } = probeCell(ctx, idx, 120);
      if (f === null && e === null) return { ok: false, conflictCell: idx, branchCell, branchVals };
      if (f === null) {
        setCell(ctx, idx, 2);
        if (!propagate(ctx, true)) return { ok: false, conflictCell: idx, branchCell, branchVals };
        changed = true;
      } else if (e === null) {
        setCell(ctx, idx, 1);
        if (!propagate(ctx, true)) return { ok: false, conflictCell: idx, branchCell, branchVals };
        changed = true;
      } else {
        let applied = false;
        for (const [c, v] of f) {
          if (e.get(c) === v && ctx.grid[c] === 0) {
            setCell(ctx, c, v);
            applied = true;
          }
        }
        if (applied) {
          if (!propagate(ctx, true)) return { ok: false, conflictCell: idx, branchCell, branchVals };
          changed = true;
        }
      }
    }
    if (!changed) break;
  }
  return { ok: true, conflictCell: -1, branchCell, branchVals };
}

function searchRows(ctx: Ctx, budget: { n: number }, region: Set<number>): number {
  const entryMark = ctx.trail.length;
  resetBounds(ctx);
  for (let lid = 0; lid < ctx.lines.length; lid++) enqueue(ctx, lid);
  if (!propagate(ctx, true)) {
    resetBounds(ctx);
    return 0;
  }
  interface RF {
    lid: number;
    placements: Uint8Array[] | null;
    cell: number;
    vals: [number, number];
    vi: number;
    mark: number;
    snapLo: Int32Array[];
    snapHi: Int32Array[];
  }
  const regionRows = new Set<number>();
  for (const idx of region) regionRows.add(ctx.rowOf[idx]);
  const colP = new Float64Array(ctx.grid.length);
  const refreshColP = (): void => {
    for (let lid = ctx.H; lid < ctx.lines.length; lid++) {
      const L = ctx.lines[lid];
      lineCounts(ctx, L);
      for (let i = 0; i < L.cells.length; i++) {
        colP[L.cells[i]] = L.total > 0 ? L.fillCnt[i] / L.total : 0.5;
      }
    }
  };
  const makeRF = (): RF => {
    const snap = snapshotBounds(ctx);
    refreshColP();
    // Next region row with fewest completions.
    let bestLine: Line | null = null;
    let bestId = -1;
    for (const lid of regionRows) {
      const L = ctx.lines[lid];
      if (L.unknowns === 0) continue;
      lineCounts(ctx, L);
      if (
        bestLine === null ||
        L.total < bestLine.total ||
        (L.total === bestLine.total && L.unknowns < bestLine.unknowns)
      ) {
        bestLine = L;
        bestId = lid;
      }
    }
    if (bestLine === null) {
      const pf = makePlaceFrame(ctx);
      return { lid: pf.lineId, placements: pf.placements, cell: pf.cell, vals: pf.vals, vi: 0, mark: ctx.trail.length, snapLo: snap.lo, snapHi: snap.hi };
    }
    const L = bestLine;
    if (L.total <= 256) {
      return { lid: bestId, placements: enumPlacements(ctx, L, true, colP), cell: -1, vals: [1, 2], vi: 0, mark: ctx.trail.length, snapLo: snap.lo, snapHi: snap.hi };
    }
    // Too many placements: branch on the row's most balanced cell.
    let bestPos = -1;
    let bestScore = -1;
    for (let i = 0; i < L.cells.length; i++) {
      const idx = L.cells[i];
      if (ctx.grid[idx] !== 0) continue;
      const score = Math.min(L.fillCnt[i], L.emptyCnt[i]);
      if (score > bestScore) {
        bestScore = score;
        bestPos = i;
      }
    }
    const cell = L.cells[bestPos];
    const vals: [number, number] = L.fillCnt[bestPos] >= L.emptyCnt[bestPos] ? [1, 2] : [2, 1];
    return { lid: -1, placements: null, cell, vals, vi: 0, mark: ctx.trail.length, snapLo: snap.lo, snapHi: snap.hi };
  };
  if (ctx.unknowns === 0) {
    const ok = validate(ctx);
    resetBounds(ctx);
    return ok ? 1 : 0;
  }
  const stack: RF[] = [makeRF()];
  let nodeCount = 0;
  const conflictDepth = (): number => {
    const L = ctx.lines[ctx.lastConflictLine];
    if (!L) return stack.length - 1;
    let cd = -1;
    for (const idx of L.cells) {
      if (ctx.grid[idx] !== 0 && ctx.cellTag[idx] > cd) cd = ctx.cellTag[idx];
    }
    return cd;
  };
  const backjump = (): void => {
    const cd = conflictDepth();
    while (stack.length - 1 > cd && stack.length > 0) {
      const f = stack.pop() as RF;
      undo(ctx, f.mark);
      restoreBounds(ctx, { lo: f.snapLo, hi: f.snapHi });
    }
  };
  while (stack.length > 0) {
    if (budget.n-- <= 0) {
      undo(ctx, entryMark);
      resetBounds(ctx);
      return -1;
    }
    nodeCount++;
    if (STAT && nodeCount % 2000 === 0) {
      console.error(`[stat] rows nodes=${nodeCount} depth=${stack.length} unknowns=${ctx.unknowns}`);
    }
    const f = stack[stack.length - 1];
    const limit = f.lid >= 0 ? (f.placements as Uint8Array[]).length : 2;
    if (f.vi >= limit) {
      undo(ctx, f.mark);
      restoreBounds(ctx, { lo: f.snapLo, hi: f.snapHi });
      stack.pop();
      continue;
    }
    if (f.vi > 0) {
      undo(ctx, f.mark);
      restoreBounds(ctx, { lo: f.snapLo, hi: f.snapHi });
    }
    f.mark = ctx.trail.length;
    ctx.curDepth = stack.length - 1;
    if (f.lid >= 0) {
      const L = ctx.lines[f.lid];
      const mask = (f.placements as Uint8Array[])[f.vi];
      for (let i = 0; i < L.cells.length; i++) {
        const idx = L.cells[i];
        if (ctx.grid[idx] === 0) setCell(ctx, idx, mask[i] ? 1 : 2);
      }
    } else {
      setCell(ctx, f.cell, f.vals[f.vi]);
    }
    f.vi++;
    if (!propagate(ctx, true)) {
      backjump();
      continue;
    }
    if (ctx.unknowns === 0) {
      if (validate(ctx)) {
        resetBounds(ctx);
        return 1;
      }
      backjump();
      continue;
    }
    if (stack.length <= 4) {
      const pr = probeRegion(ctx, region, { n: 6 });
      if (!pr.ok) {
        ctx.lastConflict = pr.conflictCell;
        backjump();
        continue;
      }
      if (ctx.unknowns === 0) {
        if (validate(ctx)) {
          resetBounds(ctx);
          return 1;
        }
        backjump();
        continue;
      }
      if (!propagate(ctx, true)) {
        backjump();
        continue;
      }
    }
    stack.push(makeRF());
  }
  resetBounds(ctx);
  return 0;
}

function parseClue(line: string): number[] {
  const parts = line.trim().split(/\s+/).filter((p) => p.length > 0).map(Number);
  if (parts.length === 1 && parts[0] === 0) return [];
  return parts.filter((p) => p > 0);
}

function solve(W: number, H: number, rowClues: number[][], colClues: number[][], budget: { n: number } = { n: 100000000 }): Int8Array {
  const grid = new Int8Array(W * H);
  const lines: Line[] = [];
  const rowOf = new Int32Array(W * H);
  const colOf = new Int32Array(W * H);
  const rowPos = new Int32Array(W * H);
  const colPos = new Int32Array(W * H);
  for (let r = 0; r < H; r++) {
    const cells: number[] = [];
    for (let c = 0; c < W; c++) {
      const idx = r * W + c;
      cells.push(idx);
      rowOf[idx] = r;
      colOf[idx] = H + c;
      rowPos[idx] = c;
      colPos[idx] = r;
    }
    lines.push(buildLine(cells, rowClues[r]));
  }
  for (let c = 0; c < W; c++) {
    const cells: number[] = [];
    for (let r = 0; r < H; r++) cells.push(r * W + c);
    lines.push(buildLine(cells, colClues[c]));
  }
  const ctx: Ctx = {
    W, H, grid, lines, rowOf, colOf, rowPos, colPos,
    unknowns: W * H,
    lastConflict: -1,
    lastConflictLine: -1,
    cellTag: new Int32Array(W * H).fill(-1),
    curDepth: 0,
    queue: [], inq: new Uint8Array(lines.length), trail: [],
    rMsg: new Float64Array(W * H), cMsg: new Float64Array(W * H),
    belief: new Float64Array(W * H), jitter: new Float64Array(W * H),
  };
  for (let lid = 0; lid < lines.length; lid++) enqueue(ctx, lid);
  const cells = W * H;
  const t0 = STAT ? Date.now() : 0;
  let solved = false;
  if (propagate(ctx)) {
    if (STAT) console.error(`[stat] ${W}x${H} propagate unknowns=${ctx.unknowns} t=${Date.now() - t0}ms`);
    if (ctx.unknowns === 0) {
      solved = validate(ctx);
    } else {
      const cleanMark = ctx.trail.length;
      // Belief propagation with descending confidence thresholds. BP runs
      // in a few outer refreshes; inside each, thresholds descend using
      // the same beliefs (propagation keeps the grid consistent).
      const thetas = [10, 7, 5, 3.5, 2.5, 1.8, 1.3, 0.9, 0.6, 0.35];
      for (let outer = 0; outer < (cells > 2500 ? 2 : 3) && ctx.unknowns > 0; outer++) {
        bpRounds(ctx, 60, 0.7, 0, 1e-4);
        budget.n -= 60 * Math.max(1, Math.round(ctx.lines.length / 14));
        for (const theta of thetas) {
          if (ctx.unknowns === 0) break;
          if (!fixConfident(ctx, theta)) break;
        }
        if (STAT) console.error(`[stat] outer=${outer} unknowns=${ctx.unknowns} t=${Date.now() - t0}ms`);
      }
      if (ctx.unknowns === 0) solved = validate(ctx);
      let needGuided = false;
      if (!solved && ctx.unknowns > 0) {
        const probeBudget = { n: Math.max(400, Math.min(1800, Math.floor(300000 / Math.sqrt(cells)))) };
        const probeMark = ctx.trail.length;
        const probeInit = probeBudget.n;
        const probeOk = probeAll(ctx, probeBudget);
        budget.n -= probeInit - probeBudget.n;
        if (STAT) console.error(`[stat] probe ok=${probeOk} unknowns=${ctx.unknowns} left=${probeBudget.n} t=${Date.now() - t0}ms`);
        if (!probeOk) {
          // Confident fixes were globally wrong; restart guided.
          needGuided = true;
        } else if (ctx.unknowns === 0) {
          solved = validate(ctx);
        } else {
          const nodeBudget = { n: Math.max(0, Math.min(1000, budget.n)) };
          const nodeInit = nodeBudget.n;
          const res = search(ctx, nodeBudget, false);
          budget.n -= nodeInit - nodeBudget.n;
          if (STAT) console.error(`[stat] search res=${res} left=${nodeBudget.n} unknowns=${ctx.unknowns} t=${Date.now() - t0}ms`);
          if (res === 1) solved = true;
          else {
            undo(ctx, probeMark);
            needGuided = true;
          }
        }
      }
      if (!solved && needGuided) {
        // Portfolio ladder from the clean propagated state. Work is
        // budgeted in rough node units shared across the whole set.
        const bpCost = Math.max(1, Math.round(ctx.lines.length / 20));
        const spendBP = (rounds: number): void => {
          budget.n -= rounds * bpCost;
        };
        // B: guided DFS on fresh beliefs.
        undo(ctx, cleanMark);
        ctx.rMsg.fill(0);
        ctx.cMsg.fill(0);
        bpRounds(ctx, 90, 0.7, 0, 3e-5);
        spendBP(90);
        {
          const gbInit = Math.max(0, Math.min(900, budget.n));
          const gb = { n: gbInit };
          const res = search(ctx, gb, true);
          budget.n -= gbInit - gb.n;
          if (STAT) console.error(`[stat] B guided res=${res} workLeft=${budget.n} t=${Date.now() - t0}ms`);
          if (res === 1) solved = true;
        }
        // C: probing-verified decimation + checkpoint probing DFS
        // (decimateSolve), then guided tail from its final state.
        if (!solved && budget.n > 2500) {
          undo(ctx, cleanMark);
          const spB = { n: 7000 };
          const workCap = Math.min(budget.n, 20000);
          const resC = decimateSolve(ctx, spB, workCap);
          budget.n -= Math.min(workCap, (7000 - spB.n) * 5 + 20000);
          if (STAT) console.error(`[stat] C decimateSolve res=${resC} unknowns=${ctx.unknowns} workLeft=${budget.n} t=${Date.now() - t0}ms`);
          if (resC === 1) solved = true;
        }
        if (!solved && budget.n > 0 && ctx.unknowns <= 900) {
          bpRounds(ctx, 30, 0.7, 0, 1e-4);
          budget.n -= 30 * Math.max(1, Math.round(ctx.lines.length / 20));
          const gb5 = { n: 4000 };
          const res5 = search(ctx, gb5, true);
          budget.n -= 4000 - gb5.n;
          if (STAT) console.error(`[stat] C guided-tail res=${res5} unknowns=${ctx.unknowns} workLeft=${budget.n} t=${Date.now() - t0}ms`);
          if (res5 === 1) solved = true;
        }
        // B2: guided DFS from clean state (warm decimation messages).
        if (!solved && budget.n > 2000) {
          undo(ctx, cleanMark);
          bpRounds(ctx, 30, 0.7, 0, 1e-4);
          budget.n -= 30 * Math.max(1, Math.round(ctx.lines.length / 20));
          const cleanSnap = new Int8Array(ctx.grid);
          let res4 = -1;
          for (const slice of [3000, 4000]) {
            if (slice === 4000) rebuildFromGrid(ctx, cleanSnap);
            const gb4 = { n: slice };
            res4 = search(ctx, gb4, true);
            budget.n -= slice - gb4.n;
            if (STAT) console.error(`[stat] B2 guided-clean slice=${slice} res=${res4} unknowns=${ctx.unknowns} workLeft=${budget.n} t=${Date.now() - t0}ms`);
            if (res4 !== -1) break;
          }
          if (res4 === 1) solved = true;
        }
        if (!solved) undo(ctx, cleanMark);
      }
    }
  }
  if (!solved) {
    for (let idx = 0; idx < grid.length; idx++) {
      if (grid[idx] === 0) grid[idx] = ctx.belief[idx] >= 0 ? 1 : 2;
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
  // Global work budget (rough node units) shared across instances.
  const TOTAL_WORK = 58000;
  let globalLeft = TOTAL_WORK;
  const cellsOf = new Map<string, number>();
  let totalCells = 0;
  let remainingCells = 0;
  for (const id of ids) {
    try {
      const first = readFileSync(join(IN, id, 'puzzle.txt'), 'utf8').split('\n')[0].trim().split(/\s+/).map(Number);
      const c = first[0] * first[1];
      cellsOf.set(id, c);
      totalCells += c;
      remainingCells += c;
    } catch {
      cellsOf.set(id, 0);
    }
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
      const cellsI = cellsOf.get(id) ?? W * H;
      const fair = remainingCells > 0 ? Math.floor((globalLeft * cellsI) / remainingCells) : globalLeft;
      const instBudget = { n: Math.floor(Math.max(2000, Math.min(globalLeft, 30000, fair * 2.2 + 2000))) };
      remainingCells -= cellsI;
      const budgetStart = instBudget.n;
      grid = solve(W, H, rowClues, colClues, instBudget);
      globalLeft -= Math.max(0, budgetStart - instBudget.n);
      if (STAT) console.error(`[stat] instance ${id} work used=${budgetStart - instBudget.n} globalLeft=${globalLeft}`);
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
      // keep going
    }
  }
}

main();
