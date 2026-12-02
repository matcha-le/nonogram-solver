// Nonogram solver: exact O(n*k) placement-DP line solving with queue
// propagation, belief propagation over line marginals, probing-verified
// decimation, probing DFS, placement DFS, and boundary-repair search
// (two decimation attempts, conflict-core region growth). All budgets
// counted in work units; deterministic throughout.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
const IN = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
// Cell states: 0 unknown, 1 filled, 2 empty.
function buildLine(cells, clue) {
  const k = clue.length;
  const offset = [];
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
function lineDP(ctx, L) {
  const n = L.cells.length;
  const grid = ctx.grid;
  if (L.unknowns === 0) {
    let ok = true;
    let bi = 0;
    let run = 0;
    for (let i = 0; i <= n; i++) {
      const v = i < n ? grid[L.cells[i]] : 2;
      if (v === 1) run++;
      else if (run > 0) {
        if (bi >= L.clue.length || L.clue[bi] !== run) { ok = false; break; }
        bi++;
        run = 0;
      }
    }
    if (ok && bi !== L.clue.length) ok = false;
    L.ok = ok;
    L.hasSnap = false;
    L.countsOk = false;
    return;
  }
  let same = L.hasSnap;
  for (let i = 0; i < n; i++) {
    const v = grid[L.cells[i]];
    if (same && L.snap[i] !== v) same = false;
    L.snap[i] = v;
  }
  if (same) return;
  L.hasSnap = true;
  L.countsOk = false;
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
          if (sPos >= L.lo[b - 1] && sPos <= L.hi[b - 1] && R[sPos * W1 + b - 1] && prefBad[i] - prefBad[sPos] === 0 && B[base + W1 + b]) { canE = 1; break; }
        }
      }
    }
    L.canEmpty[i] = canE;
  }
}
function lineCounts(ctx, L) {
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
          if (sPos >= L.lo[b - 1] && sPos <= L.hi[b - 1] && R[sPos * W1 + b - 1] && prefBad[i] - prefBad[sPos] === 0 && B[base + W1 + b]) ec += CR[sPos * W1 + b - 1] * CB[base + W1 + b];
        }
      }
    }
    L.emptyCnt[i] = ec;
  }
}
function enqueue(ctx, lineId) {
  if (!ctx.inq[lineId]) {
    ctx.inq[lineId] = 1;
    ctx.queue.push(lineId);
  }
}
function setCell(ctx, idx, val) {
  ctx.grid[idx] = val;
  ctx.cellTag[idx] = ctx.curDepth;
  ctx.trail.push(idx);
  ctx.unknowns--;
  ctx.lines[ctx.rowOf[idx]].unknowns--;
  ctx.lines[ctx.colOf[idx]].unknowns--;
  enqueue(ctx, ctx.rowOf[idx]);
  enqueue(ctx, ctx.colOf[idx]);
}
function undo(ctx, mark) {
  while (ctx.trail.length > mark) {
    const idx = ctx.trail.pop();
    if (ctx.trace) ctx.reasonOf.delete(idx);
    ctx.grid[idx] = 0;
    ctx.cellTag[idx] = -1;
    ctx.unknowns++;
    ctx.lines[ctx.rowOf[idx]].unknowns++;
    ctx.lines[ctx.colOf[idx]].unknowns++;
  }
  ctx.queue.length = 0;
  ctx.inq.fill(0);
}
function propagate(ctx, _strong = false, maxLines = Infinity) {
  const q = ctx.queue;
  let head = 0;
  let processed = 0;
  while (head < q.length) {
    if (++processed > maxLines) {
      q.length = 0;
      ctx.inq.fill(0);
      return true;
    }
    const lid = q[head++];
    ctx.inq[lid] = 0;
    const L = ctx.lines[lid];
    lineDP(ctx, L);
    if (!L.ok) {
      ctx.lastConflictLine = lid;
      if (ctx.trace) {
        const deps = [];
        for (let i = 0; i < L.cells.length; i++) if (L.snap[i] !== 0) deps.push(L.cells[i]);
        ctx.lastConflict = { lid, deps };
      }
      q.length = 0;
      ctx.inq.fill(0);
      return false;
    }
    const n = L.cells.length;
    for (let i = 0; i < n; i++) {
      const idx = L.cells[i];
      if (ctx.grid[idx] !== 0) continue;
      if (!L.canFill[i] || !L.canEmpty[i]) {
        setCell(ctx, idx, !L.canFill[i] ? 2 : 1);
        if (ctx.trace) {
          const deps = [];
          for (let j = 0; j < n; j++) if (L.snap[j] !== 0) deps.push(L.cells[j]);
          ctx.reasonOf.set(idx, { lid, deps });
        }
      }
    }
  }
  q.length = 0;
  return true;
}
function clampB(x) {
  return x > 25 ? 25 : x < -25 ? -25 : x;
}
const wtsBuf = new Float64Array(256);
function lineMarginals(ctx, L, msg, out) {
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
function lineHasUnknown(ctx, L) {
  for (let i = 0; i < L.cells.length; i++) {
    if (ctx.grid[L.cells[i]] === 0) return true;
  }
  return false;
}
function bpRounds(ctx, rounds, alpha, reinforce = 0, eps = 3e-5) {
  const marg = new Float64Array(Math.max(ctx.W, ctx.H));
  for (let r = 0; r < rounds; r++) {
    let maxDelta = 0;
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
function fixConfident(ctx, theta) {
  const batch = [];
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
function probeAll(ctx, budget) {
  for (let round = 0; round < 64; round++) {
    if (ctx.unknowns === 0) return true;
    const cand = [];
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
      const results = [];
      for (const val of [1, 2]) {
        const mark = ctx.trail.length;
        setCell(ctx, idx, val);
        const ok = propagate(ctx);
        if (ok) {
          const m = new Map();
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
function makeFrame(ctx) {
  let bestLine = null;
  let bestId = -1;
  for (let lid = 0; lid < ctx.lines.length; lid++) {
    const L = ctx.lines[lid];
    if (L.unknowns === 0) continue;
    lineCounts(ctx, L);
    if (bestLine === null || L.total < bestLine.total || (L.total === bestLine.total && (L.unknowns < bestLine.unknowns || (L.unknowns === bestLine.unknowns && lid < bestId)))) {
      bestLine = L;
      bestId = lid;
    }
  }
  const L = bestLine;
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
  const vals = ctx.belief[cell] >= 0 ? [1, 2] : [2, 1];
  return { cell, vals, vi: 0, mark: ctx.trail.length };
}
function search(ctx, budget, guided) {
  if (ctx.unknowns === 0) return validate(ctx) ? 1 : 0;
  const stack = [guided ? makeGuidedFrame(ctx) : makeFrame(ctx)];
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
      const L = ctx.lines[ctx.lastConflictLine];
      let cd = -1;
      if (L) {
        for (const idx of L.cells) {
          if (ctx.grid[idx] !== 0 && ctx.cellTag[idx] > cd) cd = ctx.cellTag[idx];
        }
      }
      while (stack.length - 1 > cd && stack.length > 0) {
        const pf = stack.pop();
        undo(ctx, pf.mark);
      }
      continue;
    }
    {
      if (ctx.unknowns === 0) {
        if (validate(ctx)) return 1;
      } else {
        pushes++;
        if (guided && ctx.unknowns <= 350 && pushes >= tailCooldown) {
          tailCooldown = pushes + 250;
          const region = new Set();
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
              const pf = stack.pop();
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
function makeGuidedFrame(ctx) {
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
  const vals = ctx.belief[bestIdx] + ctx.jitter[bestIdx] >= 0 ? [1, 2] : [2, 1];
  return { cell: bestIdx, vals, vi: 0, mark: ctx.trail.length };
}
function enumPlacements(ctx, L, dpWeight = false, colP = null) {
  lineDP(ctx, L);
  if (dpWeight) lineCounts(ctx, L);
  const n = L.cells.length;
  const k = L.clue.length;
  const W1 = k + 1;
  const snap = L.snap;
  const prefBad = L.prefBad;
  const B = L.B;
  const out = [];
  const mask = new Uint8Array(n);
  const rec = (i, b) => {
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
function makePlaceFrame(ctx) {
  let bestLine = null;
  let bestId = -1;
  for (let lid = 0; lid < ctx.lines.length; lid++) {
    const L = ctx.lines[lid];
    if (L.unknowns === 0) continue;
    lineCounts(ctx, L);
    if (bestLine === null || L.total < bestLine.total || (L.total === bestLine.total && (L.unknowns < bestLine.unknowns || (L.unknowns === bestLine.unknowns && lid < bestId)))) {
      bestLine = L;
      bestId = lid;
    }
  }
  const L = bestLine;
  if (L.total <= 96) {
    return { lineId: bestId, placements: enumPlacements(ctx, L), cell: -1, vals: [1, 2], vi: 0, mark: ctx.trail.length };
  }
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
  const vals = ctx.belief[cell] >= 0 ? [1, 2] : [2, 1];
  return { lineId: -1, placements: null, cell, vals, vi: 0, mark: ctx.trail.length };
}
function validate(ctx) {
  for (const L of ctx.lines) {
    lineDP(ctx, L);
    if (!L.ok) return false;
  }
  return true;
}
function mulberry32(a) {
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
function probeCell(ctx, idx, maxLines = 100000) {
  const sides = [];
  const reasons = [];
  const cdeps = [];
  const vmaps = [];
  for (const val of [1, 2]) {
    const mark = ctx.trail.length;
    setCell(ctx, idx, val);
    const ok = propagate(ctx, false, maxLines);
    const m = new Map();
    for (let t = mark; t < ctx.trail.length; t++) m.set(ctx.trail[t], ctx.grid[ctx.trail[t]]);
    vmaps.push(m);
    if (ctx.trace) {
      const rm = new Map();
      for (let t = mark; t < ctx.trail.length; t++) {
        const r = ctx.reasonOf.get(ctx.trail[t]);
        if (r) rm.set(ctx.trail[t], r);
      }
      reasons.push(rm);
      cdeps.push(ok ? null : ctx.lastConflict);
    } else {
      reasons.push(null);
      cdeps.push(null);
    }
    sides.push(ok ? m : null);
    undo(ctx, mark);
  }
  return { f: sides[0], e: sides[1], fR: reasons[0], eR: reasons[1], fD: cdeps[0], eD: cdeps[1], fM: vmaps[0], eM: vmaps[1] };
}
function probeFixpoint(ctx, budget) {
  let branchCell = -1;
  let branchScore = -1;
  let branchVals = [1, 2];
  for (let round = 0; round < 32; round++) {
    if (ctx.unknowns === 0) return { ok: true, branchCell, branchVals, conflictCell: -1 };
    const cand = [];
    for (let idx = 0; idx < ctx.grid.length; idx++) {
      if (ctx.grid[idx] !== 0) continue;
      const mu = Math.min(ctx.lines[ctx.rowOf[idx]].unknowns, ctx.lines[ctx.colOf[idx]].unknowns);
      if (mu <= 24 || ctx.unknowns <= 300) cand.push(idx);
    }
    if (cand.length === 0) {
      const all = [];
      for (let idx = 0; idx < ctx.grid.length; idx++) if (ctx.grid[idx] === 0) all.push(idx);
      all.sort((a, b) => Math.abs(ctx.belief[b]) - Math.abs(ctx.belief[a]) || a - b);
      for (let i = 0; i < Math.min(120, all.length); i++) cand.push(all[i]);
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
      const { f, e, fR, eR, fD, eD, fM, eM } = probeCell(ctx, idx);
      if (f === null && e === null) {
        if (ctx.trace) ctx.lastConflictInfo = { cell: idx, fD, eD, fR, eR, fM, eM };
        return { ok: false, branchCell, branchVals, conflictCell: idx };
      }
      if (f === null) {
        setCell(ctx, idx, 2);
        if (ctx.trace) ctx.reasonOf.set(idx, { lid: -3, deps: [], c: idx, fD, fR, fM });
        if (!propagate(ctx)) {
          if (ctx.trace) ctx.lastConflictInfo = { cell: idx, fD: ctx.lastConflict, eD: null, fR: null, eR: null, fM: null, eM: null };
          return { ok: false, branchCell, branchVals, conflictCell: idx };
        }
        changed = true;
      } else if (e === null) {
        setCell(ctx, idx, 1);
        if (ctx.trace) ctx.reasonOf.set(idx, { lid: -3, deps: [], c: idx, eD, eR, eM });
        if (!propagate(ctx)) {
          if (ctx.trace) ctx.lastConflictInfo = { cell: idx, fD: ctx.lastConflict, eD: null, fR: null, eR: null, fM: null, eM: null };
          return { ok: false, branchCell, branchVals, conflictCell: idx };
        }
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
            if (ctx.trace) ctx.reasonOf.set(c, { lid: -2, deps: [], c: idx, fR, eR, fM, eM });
            applied = true;
          }
        }
        if (applied) {
          if (!propagate(ctx)) {
            if (ctx.trace) ctx.lastConflictInfo = { cell: idx, fD: ctx.lastConflict, eD: null, fR: null, eR: null, fM: null, eM: null };
            return { ok: false, branchCell, branchVals, conflictCell: idx };
          }
          changed = true;
        }
      }
    }
    if (!changed) break;
  }
  return { ok: true, branchCell, branchVals, conflictCell: -1 };
}
function searchProbe(ctx, nodeBudget, probePerNode, region = null, jitterSeed = 0) {
  let noise = null;
  if (jitterSeed !== 0) {
    noise = new Float64Array(ctx.grid.length);
    let s = jitterSeed >>> 0;
    for (let i = 0; i < noise.length; i++) {
      s = (s + 0x6d2b79f5) >>> 0;
      let z = s;
      z = Math.imul(z ^ (z >>> 15), z | 1);
      z ^= z + Math.imul(z ^ (z >>> 7), z | 61);
      noise[i] = (((z ^ (z >>> 14)) >>> 0) / 4294967296 - 0.5) * 0.3;
    }
  }
  const root = probeFixpoint(ctx, { n: probePerNode * 4 });
  if (!root.ok) {
    ctx.lastConflict = root.conflictCell;
    return 0;
  }
  if (ctx.unknowns === 0) return validate(ctx) ? 1 : 0;
  const makePF = (pf) => {
    let cell = pf.branchCell;
    let vals = pf.branchVals;
    if (region !== null) {
      let bestScore = -1;
      cell = -1;
      for (const idx of region) {
        if (ctx.grid[idx] !== 0) continue;
        const mu = Math.min(ctx.lines[ctx.rowOf[idx]].unknowns, ctx.lines[ctx.colOf[idx]].unknowns);
        const sc = Math.abs(ctx.belief[idx]) / (1 + mu / 6) + (noise ? noise[idx] : 0);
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
  const stack = [makePF(root)];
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
      const L = ctx.lines[ctx.lastConflictLine];
      let cd = -1;
      if (L) {
        for (const idx of L.cells) {
          if (ctx.grid[idx] !== 0 && ctx.cellTag[idx] > cd) cd = ctx.cellTag[idx];
        }
      }
      while (stack.length - 1 > cd && stack.length > 0) {
        const pf = stack.pop();
        undo(ctx, pf.mark);
      }
      continue;
    }
    if (true) {
      if (ctx.unknowns === 0) {
        if (validate(ctx)) return 1;
        continue;
      }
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
function decimate3(ctx, maxRounds, alpha) {
  const checkpoints = [ctx.trail.length];
  for (let round = 0; round < maxRounds; round++) {
    const roundStartU = ctx.unknowns;
    if (ctx.unknowns === 0) return { status: validate(ctx) ? 'solved' : 'inconsistent', checkpoints, rounds: round };
    if (ctx.unknowns <= 400) return { status: 'stuck', checkpoints, rounds: round };
    bpRounds(ctx, 8, alpha, 0, 1e-3);
    const cand = [];
    for (let idx = 0; idx < ctx.grid.length; idx++) {
      if (ctx.grid[idx] === 0) cand.push(idx);
    }
    cand.sort((a, b) => Math.abs(ctx.belief[b]) - Math.abs(ctx.belief[a]) || a - b);
    const probeTop = cand.slice(0, 28);
    const beliefFixes = [];
    for (const idx of probeTop) {
      if (ctx.grid[idx] !== 0) continue;
      const { f, e } = probeCell(ctx, idx);
      if (f === null && e === null) return { status: 'inconsistent', checkpoints, rounds: round };
      if (f === null) {
        setCell(ctx, idx, 2);
        if (!propagate(ctx)) return { status: 'inconsistent', checkpoints, rounds: round };
      } else if (e === null) {
        setCell(ctx, idx, 1);
        if (!propagate(ctx)) return { status: 'inconsistent', checkpoints, rounds: round };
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
          return { status: 'inconsistent', checkpoints, rounds: round };
        }
      }
      fixed++;
    }
    if (ctx.unknowns >= roundStartU) return { status: 'stuck', checkpoints, rounds: round };
    checkpoints.push(ctx.trail.length);
  }
  return { status: 'stuck', checkpoints, rounds: maxRounds };
}
function decimateSolve(ctx, nodeBudgetTotal, workBudget) {
  const cleanMark = ctx.trail.length;
  const attempts = [
    { seed: 0, jitter: 0, alpha: 0.7 },
    { seed: 111, jitter: 0.6, alpha: 0.7 },
    { seed: 222, jitter: 0.6, alpha: 0.5 },
    { seed: 333, jitter: 1.2, alpha: 0.6 },
    { seed: 444, jitter: 0.3, alpha: 0.85 },
  ];
  let attCount = 0;
  let roundsTotal = 0;
  let minU = ctx.unknowns;
  const nodeInit = nodeBudgetTotal.n;
  const workInit = workBudget.n;
  const spent = () => attCount * 6000 + roundsTotal * 140 + (nodeInit - nodeBudgetTotal.n) * 8;
  for (const att of attempts) {
    if (attCount >= 2) break;
    if (spent() > workInit) break;
    attCount++;
    undo(ctx, cleanMark);
    const rng = mulberry32(att.seed * 7919 + ctx.W * 131 + ctx.H);
    for (let idx = 0; idx < ctx.grid.length; idx++) {
      ctx.rMsg[idx] = (rng() * 2 - 1) * att.jitter;
      ctx.cMsg[idx] = (rng() * 2 - 1) * att.jitter;
    }
    const roundsCap = Math.max(10, Math.min(220, Math.floor((workInit - spent()) / 140)));
    const { status, checkpoints, rounds } = decimate3(ctx, roundsCap, att.alpha);
    roundsTotal += rounds;
    if (ctx.unknowns < minU) minU = ctx.unknowns;
    if (status === 'solved') { workBudget.n -= spent(); workBudget.minU = minU; return 1; }
    const backs = [[0, 300, 80], [3, 300, 80], [6, 300, 80], [10, 2500, 90], [16, 2500, 90]];
    for (const [back, cap, ppn] of backs) {
      const ci = Math.max(0, checkpoints.length - 1 - back);
      undo(ctx, checkpoints[ci]);
      const nodeCap = Math.max(0, Math.min(cap, Math.floor((workInit - spent()) / 8)));
      if (nodeCap <= 0) break;
      const backBudget = { n: Math.min(nodeBudgetTotal.n, nodeCap) };
      if (ctx.unknowns < minU) minU = ctx.unknowns;
      const res = searchProbe(ctx, backBudget, ppn);
      nodeBudgetTotal.n -= Math.min(nodeBudgetTotal.n, nodeCap) - backBudget.n;
      if (res === 1) { workBudget.n -= spent(); workBudget.minU = minU; return 1; }
      if (nodeBudgetTotal.n <= 0) break;
      if (spent() > workInit) break;
      if (ci === 0) break;
    }
    if (nodeBudgetTotal.n <= 0) break;
  }
  workBudget.n -= spent();
  workBudget.minU = minU;
  undo(ctx, cleanMark);
  return 0;
}
function rebuildFromGrid(ctx, snap) {
  if (ctx.trace) ctx.reasonOf.clear();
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
function probeRegion(ctx, region, budget) {
  for (let round = 0; round < 24; round++) {
    const cand = [];
    for (const idx of region) {
      if (ctx.grid[idx] === 0) cand.push(idx);
    }
    if (cand.length === 0) return { ok: true, conflictCell: -1 };
    cand.sort((a, b) => {
      const sa = ctx.lines[ctx.rowOf[a]].unknowns + ctx.lines[ctx.colOf[a]].unknowns;
      const sb = ctx.lines[ctx.rowOf[b]].unknowns + ctx.lines[ctx.colOf[b]].unknowns;
      return sa - sb || a - b;
    });
    let changed = false;
    for (const idx of cand) {
      if (ctx.grid[idx] !== 0) continue;
      if (budget.n-- <= 0) return { ok: true, conflictCell: -1 };
      const { f, e } = probeCell(ctx, idx, 120);
      if (f === null && e === null) return { ok: false, conflictCell: idx };
      if (f === null) {
        setCell(ctx, idx, 2);
        if (!propagate(ctx, true)) return { ok: false, conflictCell: idx };
        changed = true;
      } else if (e === null) {
        setCell(ctx, idx, 1);
        if (!propagate(ctx, true)) return { ok: false, conflictCell: idx };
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
          if (!propagate(ctx, true)) return { ok: false, conflictCell: idx };
          changed = true;
        }
      }
    }
    if (!changed) break;
  }
  return { ok: true, conflictCell: -1 };
}
function searchRows(ctx, budget, region) {
  const entryMark = ctx.trail.length;
  for (let lid = 0; lid < ctx.lines.length; lid++) enqueue(ctx, lid);
  if (!propagate(ctx)) return 0;
  const regionRows = new Set();
  for (const idx of region) regionRows.add(ctx.rowOf[idx]);
  const colP = new Float64Array(ctx.grid.length);
  const refreshColP = () => {
    for (let lid = ctx.H; lid < ctx.lines.length; lid++) {
      const L = ctx.lines[lid];
      lineCounts(ctx, L);
      for (let i = 0; i < L.cells.length; i++) {
        colP[L.cells[i]] = L.total > 0 ? L.fillCnt[i] / L.total : 0.5;
      }
    }
  };
  const makeRF = () => {
    refreshColP();
    let bestLine = null;
    let bestId = -1;
    for (const lid of regionRows) {
      const L = ctx.lines[lid];
      if (L.unknowns === 0) continue;
      lineCounts(ctx, L);
      if (bestLine === null || L.total < bestLine.total || (L.total === bestLine.total && L.unknowns < bestLine.unknowns)) {
        bestLine = L;
        bestId = lid;
      }
    }
    if (bestLine === null) {
      const pf = makePlaceFrame(ctx);
      return { lid: pf.lineId, placements: pf.placements, cell: pf.cell, vals: pf.vals, vi: 0, mark: ctx.trail.length };
    }
    const L = bestLine;
    if (L.total <= 256) {
      return { lid: bestId, placements: enumPlacements(ctx, L, true, colP), cell: -1, vals: [1, 2], vi: 0, mark: ctx.trail.length };
    }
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
    const vals = L.fillCnt[bestPos] >= L.emptyCnt[bestPos] ? [1, 2] : [2, 1];
    return { lid: -1, placements: null, cell, vals, vi: 0, mark: ctx.trail.length };
  };
  if (ctx.unknowns === 0) return validate(ctx) ? 1 : 0;
  const stack = [makeRF()];
  const conflictDepth = () => {
    const L = ctx.lines[ctx.lastConflictLine];
    if (!L) return stack.length - 1;
    let cd = -1;
    for (const idx of L.cells) {
      if (ctx.grid[idx] !== 0 && ctx.cellTag[idx] > cd) cd = ctx.cellTag[idx];
    }
    return cd;
  };
  const backjump = () => {
    const cd = conflictDepth();
    while (stack.length - 1 > cd && stack.length > 0) {
      const f = stack.pop();
      undo(ctx, f.mark);
    }
  };
  while (stack.length > 0) {
    if (budget.n-- <= 0) {
      undo(ctx, entryMark);
      return -1;
    }
    const f = stack[stack.length - 1];
    const limit = f.lid >= 0 ? f.placements.length : 2;
    if (f.vi >= limit) {
      undo(ctx, f.mark);
      stack.pop();
      continue;
    }
    if (f.vi > 0) undo(ctx, f.mark);
    f.mark = ctx.trail.length;
    ctx.curDepth = stack.length - 1;
    if (f.lid >= 0) {
      const L = ctx.lines[f.lid];
      const mask = f.placements[f.vi];
      for (let i = 0; i < L.cells.length; i++) {
        const idx = L.cells[i];
        if (ctx.grid[idx] === 0) setCell(ctx, idx, mask[i] ? 1 : 2);
      }
    } else {
      setCell(ctx, f.cell, f.vals[f.vi]);
    }
    f.vi++;
    if (!propagate(ctx)) {
      backjump();
      continue;
    }
    if (ctx.unknowns === 0) {
      if (validate(ctx)) return 1;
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
        if (validate(ctx)) return 1;
        backjump();
        continue;
      }
      if (!propagate(ctx)) {
        backjump();
        continue;
      }
    }
    stack.push(makeRF());
  }
  return 0;
}
function runDecimation(ctx, cleanMark, seed, jitter, alpha) {
  undo(ctx, cleanMark);
  const rng = mulberry32(seed * 7919 + ctx.W * 131 + ctx.H);
  for (let idx = 0; idx < ctx.grid.length; idx++) {
    ctx.rMsg[idx] = (rng() * 2 - 1) * jitter;
    ctx.cMsg[idx] = (rng() * 2 - 1) * jitter;
  }
  const { status, rounds } = decimate3(ctx, 220, alpha);
  return { status, grid: new Int8Array(ctx.grid), unknowns: ctx.unknowns, rounds };
}
const LFV_PREF = new Int32Array(128);
const LFV_R = new Uint8Array(128 * 64);
const LFV_B = new Uint8Array(128 * 64);
function lineForcedVal(L, snap, pos) {
  const n = L.cells.length;
  const k = L.clue.length;
  const W1 = k + 1;
  const prefBad = LFV_PREF;
  for (let i = 0; i < n; i++) prefBad[i + 1] = prefBad[i] + (snap[i] === 2 ? 1 : 0);
  const R = LFV_R;
  const B = LFV_B;
  R.fill(0, 0, (n + 1) * W1);
  B.fill(0, 0, (n + 1) * W1);
  R[0] = 1;
  for (let i = 0; i <= n; i++) {
    for (let b = L.bLo[i]; b <= L.bHi[i]; b++) {
      if (!R[i * W1 + b]) continue;
      if (i < n && snap[i] !== 1) R[(i + 1) * W1 + b] = 1;
      if (b < k && i >= L.lo[b] && i <= L.hi[b]) {
        const e = i + L.clue[b];
        if (e <= n && prefBad[e] - prefBad[i] === 0) {
          if (e === n) R[n * W1 + b + 1] = 1;
          else if (snap[e] !== 1) R[(e + 1) * W1 + b + 1] = 1;
        }
      }
    }
  }
  B[n * W1 + k] = 1;
  for (let i = n; i >= 0; i--) {
    for (let b = L.bHi[i]; b >= L.bLo[i]; b--) {
      if (i === n && b === k) continue;
      let ok = 0;
      if (i < n && snap[i] !== 1 && B[(i + 1) * W1 + b]) ok = 1;
      if (!ok && b < k && i >= L.lo[b] && i <= L.hi[b]) {
        const e = i + L.clue[b];
        if (e <= n && prefBad[e] - prefBad[i] === 0) {
          if (e === n) { if (B[n * W1 + b + 1]) ok = 1; }
          else if (snap[e] !== 1 && B[(e + 1) * W1 + b + 1]) ok = 1;
        }
      }
      B[i * W1 + b] = ok;
    }
  }
  if (!B[0]) return -1;
  let canF = 0;
  for (let b = 0; b < k && !canF; b++) {
    const len = L.clue[b];
    for (let s = Math.max(L.lo[b], pos - len + 1); s <= Math.min(L.hi[b], pos); s++) {
      if (!R[s * W1 + b]) continue;
      const e = s + len;
      if (prefBad[e] - prefBad[s] !== 0) continue;
      const tail = e === n ? B[n * W1 + b + 1] : snap[e] !== 1 && B[(e + 1) * W1 + b + 1];
      if (tail) { canF = 1; break; }
    }
  }
  let canE = 0;
  if (snap[pos] !== 1) {
    const base = pos * W1;
    for (let b = L.bLo[pos]; b <= Math.min(k, L.bHi[pos] + 1); b++) {
      if (R[base + b] && B[base + W1 + b]) { canE = 1; break; }
      if (b > 0) {
        const len = L.clue[b - 1];
        const s = pos - len;
        if (s >= L.lo[b - 1] && s <= L.hi[b - 1] && R[s * W1 + b - 1] && prefBad[pos] - prefBad[s] === 0 && B[base + W1 + b]) { canE = 1; break; }
      }
    }
  }
  if (!canF) return 2;
  if (!canE) return 1;
  return 0;
}
// Boundary-repair search: two decimation attempts define a confident
// boundary (agreed fixes); placement DFS and probing DFS solve the
// residual region. Proven-infeasible boundaries grow the region by
// refined conflict cores and probe-sweep suspects.
function repairSolve(ctx, cleanMark, nodeBudget) {
  const A = runDecimation(ctx, cleanMark, 0, 0, 0.7);
  nodeBudget.n -= 6000 + A.rounds * 140;
  if (A.status === 'solved') return 1;
  const B = runDecimation(ctx, cleanMark, 333, 1.2, 0.5);
  nodeBudget.n -= 6000 + B.rounds * 140;
  if (B.status === 'solved') return 1;
  const GA = A.grid;
  const GB = B.grid;
  const region = new Set();
  for (let idx = 0; idx < GA.length; idx++) {
    if (GA[idx] === 0 || GA[idx] !== GB[idx]) region.add(idx);
  }
  const W = ctx.W;
  const H = ctx.H;
  let bg = new Int8Array(GA.length);
  ctx.trace = true;
  const rebuild = () => {
    bg = new Int8Array(GA);
    for (const idx of region) bg[idx] = 0;
    return rebuildFromGrid(ctx, bg);
  };
  const dilate = (radius) => {
    const src = [...region];
    for (const idx of src) {
      const r = Math.floor(idx / W);
      const c = idx % W;
      for (let dr = -radius; dr <= radius; dr++) {
        const rr = r + dr;
        if (rr < 0 || rr >= H) continue;
        for (let dc = -radius; dc <= radius; dc++) {
          const cc = c + dc;
          if (cc < 0 || cc >= W) continue;
          region.add(rr * W + cc);
        }
      }
    }
  };
  const growByCore = (core) => {
    let added = 0;
    for (const idx of core) {
      if (!region.has(idx)) {
        region.add(idx);
        added++;
      }
    }
    return added;
  };
  const posInLine = (lid, idx) => (lid < ctx.H ? ctx.rowPos[idx] : ctx.colPos[idx]);
  const snapScratch = new Int8Array(128);
  const snapFromDeps = (L, lid, deps, valOf) => {
    snapScratch.fill(0, 0, L.cells.length);
    for (const d of deps) snapScratch[posInLine(lid, d)] = valOf(d);
    return snapScratch;
  };
  const refineCache = new Map();
  const snapKey = (L, lid, deps, valOf) => {
    const s = snapFromDeps(L, lid, deps, valOf);
    let key = lid + '|';
    for (let i = 0; i < L.cells.length; i++) key += s[i];
    return key;
  };
  const refineLineReason = (lid, deps, pos, val, valOf) => {
    if (deps.length <= 8) return deps;
    const L = ctx.lines[lid];
    const key = snapKey(L, lid, deps, valOf) + '|' + pos;
    const hit = refineCache.get(key);
    if (hit) return hit.map((p) => L.cells[p]);
    let cur = deps.slice();
    for (const x of deps) {
      const trial = cur.filter((d) => d !== x);
      if (lineForcedVal(L, snapFromDeps(L, lid, trial, valOf), pos) === val) cur = trial;
    }
    if (refineCache.size < 30000) refineCache.set(key, cur.map((d) => posInLine(lid, d)));
    return cur;
  };
  const refineConflictDeps = (lid, deps, valOf) => {
    if (deps.length <= 8) return deps;
    const L = ctx.lines[lid];
    const key = snapKey(L, lid, deps, valOf) + '|C';
    const hit = refineCache.get(key);
    if (hit) return hit.map((p) => L.cells[p]);
    let cur = deps.slice();
    for (const x of deps) {
      const trial = cur.filter((d) => d !== x);
      if (lineForcedVal(L, snapFromDeps(L, lid, trial, valOf), 0) === -1) cur = trial;
    }
    if (refineCache.size < 30000) refineCache.set(key, cur.map((d) => posInLine(lid, d)));
    return cur;
  };
  const supportMemo = new Map();
  const supportMain = (idx) => {
    if (bg[idx] !== 0) return new Set([idx]);
    const hit = supportMemo.get(idx);
    if (hit) return hit;
    const out = new Set();
    supportMemo.set(idx, out);
    const r = ctx.reasonOf.get(idx);
    if (!r) return out;
    if (r.lid >= 0) {
      const refined = refineLineReason(r.lid, r.deps, posInLine(r.lid, idx), ctx.grid[idx], (d) => ctx.grid[d]);
      for (const d of refined) for (const x of supportMain(d)) out.add(x);
    } else if (r.lid === -2) {
      for (const x of supportBranch(r.fR, r.fM, idx, r.c)) out.add(x);
      for (const x of supportBranch(r.eR, r.eM, idx, r.c)) out.add(x);
    } else if (r.lid === -3) {
      if (r.fD) for (const x of supportConflictBranch(r.fD, r.fR, r.fM, r.c)) out.add(x);
      if (r.eD) for (const x of supportConflictBranch(r.eD, r.eR, r.eM, r.c)) out.add(x);
    }
    return out;
  };
  const supportBranch = (br, bm, idx, c) => {
    const out = new Set();
    if (idx === c) return out;
    if (bg[idx] !== 0) { out.add(idx); return out; }
    const r = br.get(idx);
    if (!r) return supportMain(idx);
    const valOf = (d) => bm.get(d) ?? ctx.grid[d];
    const refined = refineLineReason(r.lid, r.deps, posInLine(r.lid, idx), bm.get(idx), valOf);
    for (const d of refined) {
      if (d === c) continue;
      if (bg[d] !== 0) out.add(d);
      else if (br.has(d)) for (const x of supportBranch(br, bm, d, c)) out.add(x);
      else for (const x of supportMain(d)) out.add(x);
    }
    return out;
  };
  const supportConflictBranch = (cd, br, bm, c) => {
    const out = new Set();
    const valOf = (d) => bm.get(d) ?? ctx.grid[d];
    const refined = refineConflictDeps(cd.lid, cd.deps, valOf);
    for (const d of refined) {
      if (d === c) continue;
      if (bg[d] !== 0) out.add(d);
      else if (br.has(d)) for (const x of supportBranch(br, bm, d, c)) out.add(x);
      else for (const x of supportMain(d)) out.add(x);
    }
    return out;
  };
  const supportConflictMain = (cd) => {
    const out = new Set();
    const refined = refineConflictDeps(cd.lid, cd.deps, (d) => ctx.grid[d]);
    for (const d of refined) for (const x of supportMain(d)) out.add(x);
    return out;
  };
  const coreFromInfo = () => {
    const info = ctx.lastConflictInfo;
    if (!info) return new Set();
    supportMemo.clear();
    const core = new Set();
    if (info.fD) {
      const part = info.fR ? supportConflictBranch(info.fD, info.fR, info.fM, info.cell) : supportConflictMain(info.fD);
      for (const x of part) core.add(x);
    }
    if (info.eD) {
      const part = info.eR ? supportConflictBranch(info.eD, info.eR, info.eM, info.cell) : supportConflictMain(info.eD);
      for (const x of part) core.add(x);
    }
    return core;
  };
  const sweepSuspects = (maxProbes) => {
    const suspects = new Set();
    let probes = maxProbes;
    for (let idx = 0; idx < ctx.grid.length && probes > 0; idx++) {
      if (ctx.grid[idx] !== 0) continue;
      probes--;
      nodeBudget.n -= 12;
      for (const val of [1, 2]) {
        const mark = ctx.trail.length;
        setCell(ctx, idx, val);
        if (!propagate(ctx) && ctx.lastConflict) {
          supportMemo.clear();
          for (const j of supportConflictMain(ctx.lastConflict)) suspects.add(j);
        }
        undo(ctx, mark);
      }
    }
    return suspects;
  };
  let restartSeed = 1000;
  for (let iter = 0; iter < 20; iter++) {
    if (nodeBudget.n <= 0) break;
    ctx.trace = true;
    const propOk = rebuild();
    if (!propOk) {
      supportMemo.clear();
      const core = ctx.lastConflict ? supportConflictMain(ctx.lastConflict) : new Set();
      const added = growByCore(core) + growByCore(sweepSuspects(400));
      if (added === 0) break;
      continue;
    }
    if (ctx.unknowns === 0) {
      if (validate(ctx)) { ctx.trace = false; return 1; }
      break;
    }
    ctx.trace = false;
    {
      const rs = { n: Math.min(nodeBudget.n, 12000) };
      const rsInit = rs.n;
      const rres = searchRows(ctx, rs, region);
      nodeBudget.n -= rsInit - rs.n;
      if (rres === 1) return 1;
      if (rres === 0) {
        ctx.trace = true;
        rebuild();
        const pf0 = probeFixpoint(ctx, { n: 700 });
        nodeBudget.n -= 600;
        let added0 = 0;
        if (!pf0.ok) added0 += growByCore(coreFromInfo());
        added0 += growByCore(sweepSuspects(600));
        if (added0 === 0) dilate(2);
        continue;
      }
    }
    let res = -1;
    let sawZero = false;
    for (let r = 0; r < 2; r++) {
      rebuild();
      const slice = { n: Math.min(1500, Math.floor(nodeBudget.n / 8)) };
      const sliceInit = slice.n;
      res = searchProbe(ctx, slice, 80, region, r === 0 ? 0 : restartSeed + r);
      nodeBudget.n -= (sliceInit - slice.n) * 8;
      if (res === 1) return 1;
      if (res === 0) { sawZero = true; break; }
      if (nodeBudget.n <= 0) break;
    }
    restartSeed += 100;
    ctx.trace = true;
    rebuild();
    const pf = probeFixpoint(ctx, { n: 700 });
    nodeBudget.n -= 600;
    let added = 0;
    if (!pf.ok) added += growByCore(coreFromInfo());
    added += growByCore(sweepSuspects(600));
    if (added === 0) dilate(2);
  }
  ctx.trace = false;
  undo(ctx, cleanMark);
  return 0;
}
function parseClue(line) {
  const parts = line.trim().split(/\s+/).filter((p) => p.length > 0).map(Number);
  if (parts.length === 1 && parts[0] === 0) return [];
  return parts.filter((p) => p > 0);
}
function solve(W, H, rowClues, colClues, budget = { n: 100000000 }) {
  const grid = new Int8Array(W * H);
  const lines = [];
  const rowOf = new Int32Array(W * H);
  const colOf = new Int32Array(W * H);
  const rowPos = new Int32Array(W * H);
  const colPos = new Int32Array(W * H);
  for (let r = 0; r < H; r++) {
    const cells = [];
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
    const cells = [];
    for (let r = 0; r < H; r++) cells.push(r * W + c);
    lines.push(buildLine(cells, colClues[c]));
  }
  const ctx = {
    W, H, grid, lines, rowOf, colOf, rowPos, colPos,
    unknowns: W * H,
    lastConflict: -1,
    lastConflictLine: -1,
    cellTag: new Int32Array(W * H).fill(-1),
    curDepth: 0,
    queue: [], inq: new Uint8Array(lines.length), trail: [],
    rMsg: new Float64Array(W * H), cMsg: new Float64Array(W * H),
    belief: new Float64Array(W * H), jitter: new Float64Array(W * H),
    trace: false, reasonOf: new Map(), lastConflict: null, lastConflictInfo: null,
  };
  for (let lid = 0; lid < lines.length; lid++) enqueue(ctx, lid);
  const cells = W * H;
  let solved = false;
  if (propagate(ctx)) {
    if (ctx.unknowns === 0) {
      solved = validate(ctx);
    } else {
      const cleanMark = ctx.trail.length;
      const thetas = [10, 7, 5, 3.5, 2.5, 1.8, 1.3, 0.9, 0.6, 0.35];
      for (let outer = 0; outer < (cells > 2500 ? 2 : 3) && ctx.unknowns > 0; outer++) {
        bpRounds(ctx, 60, 0.7, 0, 1e-4);
        budget.n -= 60 * Math.max(1, Math.round(ctx.lines.length / 14));
        for (const theta of thetas) {
          if (ctx.unknowns === 0) break;
          if (!fixConfident(ctx, theta)) break;
        }
      }
      if (ctx.unknowns === 0) solved = validate(ctx);
      let needGuided = false;
      if (!solved && ctx.unknowns > 0) {
        const probeBudget = { n: Math.max(400, Math.min(1800, Math.floor(300000 / Math.sqrt(cells)))) };
        const probeMark = ctx.trail.length;
        const probeInit = probeBudget.n;
        const probeOk = probeAll(ctx, probeBudget);
        budget.n -= probeInit - probeBudget.n;
        if (!probeOk) {
          needGuided = true;
        } else if (ctx.unknowns === 0) {
          solved = validate(ctx);
        } else {
          const nodeBudget = { n: Math.max(0, Math.min(1000, budget.n)) };
          const nodeInit = nodeBudget.n;
          const res = search(ctx, nodeBudget, false);
          budget.n -= nodeInit - nodeBudget.n;
          if (res === 1) solved = true;
          else {
            undo(ctx, probeMark);
            needGuided = true;
          }
        }
      }
      if (!solved && needGuided) {
        const bpCost = 2;
        const spendBP = (rounds) => {
          budget.n -= rounds * bpCost;
        };
        let c1MinU = 99999;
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
          if (res === 1) solved = true;
        }
        if (!solved && budget.n > 2500) {
          undo(ctx, cleanMark);
          const spB = { n: 20000 };
          const wb = { n: Math.min(budget.n, 42000) };
          const wbInit = wb.n;
          const resC = decimateSolve(ctx, spB, wb);
          budget.n -= wbInit - wb.n;
          c1MinU = wb.minU ?? 99999;
          if (resC === 1) solved = true;
        }
        if (!solved && budget.n > 2500) {
          undo(ctx, cleanMark);
          const spInit = Math.min(budget.n, c1MinU > 700 ? 8000 : 36000);
          const spB = { n: spInit };
          const resC = repairSolve(ctx, cleanMark, spB);
          budget.n -= spInit - spB.n;
          if (resC === 1) solved = true;
        }
        if (!solved && budget.n > 3000 && ctx.unknowns <= 900) {
          bpRounds(ctx, 30, 0.7, 0, 1e-4);
          budget.n -= 30 * Math.max(1, Math.round(ctx.lines.length / 20));
          const gb5 = { n: 4000 };
          const res5 = search(ctx, gb5, true);
          budget.n -= 4000 - gb5.n;
          if (res5 === 1) solved = true;
        }
        if (!solved && budget.n > 3000) {
          undo(ctx, cleanMark);
          bpRounds(ctx, 30, 0.7, 0, 1e-4);
          budget.n -= 30 * Math.max(1, Math.round(ctx.lines.length / 20));
          const cleanSnap = new Int8Array(ctx.grid);
          let res4 = -1;
          for (const slice of [3000, 6000]) {
            if (slice === 6000) rebuildFromGrid(ctx, cleanSnap);
            const gb4 = { n: slice };
            res4 = search(ctx, gb4, true);
            budget.n -= slice - gb4.n;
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
function main() {
  let ids = [];
  try {
    ids = readdirSync(IN).sort();
  } catch {
    return;
  }
  const TOTAL_WORK = 88000;
  let globalLeft = TOTAL_WORK;
  const cellsOf = new Map();
  let remainingCells = 0;
  for (const id of ids) {
    try {
      const first = readFileSync(join(IN, id, 'puzzle.txt'), 'utf8').split('\n')[0].trim().split(/\s+/).map(Number);
      const c = first[0] * first[1];
      cellsOf.set(id, c);
      remainingCells += c;
    } catch {
      cellsOf.set(id, 0);
    }
  }
  for (const id of ids) {
    let W = 0;
    let H = 0;
    let grid = null;
    try {
      const text = readFileSync(join(IN, id, 'puzzle.txt'), 'utf8');
      const lines = text.split('\n');
      const dims = lines[0].trim().split(/\s+/).map(Number);
      W = dims[0];
      H = dims[1];
      const rowClues = [];
      const colClues = [];
      for (let r = 0; r < H; r++) rowClues.push(parseClue(lines[1 + r] ?? '0'));
      for (let c = 0; c < W; c++) colClues.push(parseClue(lines[1 + H + c] ?? '0'));
      const cellsI = cellsOf.get(id) ?? W * H;
      const fair = remainingCells > 0 ? Math.floor((globalLeft * cellsI) / remainingCells) : globalLeft;
      const instBudget = { n: Math.floor(Math.max(2000, Math.min(globalLeft, 42000, fair * 2.4 + 3000))) };
      remainingCells -= cellsI;
      const budgetStart = instBudget.n;
      grid = solve(W, H, rowClues, colClues, instBudget);
      globalLeft -= Math.min(budgetStart, Math.max(0, budgetStart - instBudget.n));
    } catch {
      grid = null;
    }
    if (W <= 0 || H <= 0) continue;
    const rows = [];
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
    }
  }
}
main();
