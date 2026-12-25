/* Offline JavaScript port of the Phase 1 Quant Lab engine.
 * Zero external dependencies. Seeded synthetic data for all 4 models:
 *   1. Particle Filter (hidden stochastic volatility)
 *   2. Merton Jumps (jump-diffusion estimation)
 *   3. Hierarchical Risk Parity (average-linkage clustering + bisection)
 *   4. Thompson Sampling (Beta-Bernoulli bandit)
 */

(function (global) {
  "use strict";

  function mulberry32(seed) {
    let s = seed >>> 0;
    return function () {
      s = (s + 0x6d2b79f5) | 0;
      let t = Math.imul(s ^ (s >>> 15), 1 | s);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function gauss(rng) {
    const u = Math.max(1e-12, rng());
    const v = rng();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  }

  function clamp(x, lo, hi) {
    return x < lo ? lo : x > hi ? hi : x;
  }

  function median(xs) {
    if (!xs.length) return 0;
    const s = xs.slice().sort((a, b) => a - b);
    const mid = (s.length / 2) | 0;
    return s.length % 2 === 1 ? s[mid] : 0.5 * (s[mid - 1] + s[mid]);
  }

  function lnGamma(z) {
    const c = [
      676.5203681218851, -1259.1392167224028, 771.3234287776531, -176.6150291621406,
      12.507343278686905, -0.13857109526572012, 9.984369578019572e-6, 1.5056327351493116e-7,
    ];
    if (z < 0.5) return Math.log(Math.PI / Math.sin(Math.PI * z)) - lnGamma(1 - z);
    let zz = z - 1;
    let x = 0.99999999999980993;
    for (let i = 0; i < c.length; i++) x += c[i] / (zz + i + 1);
    const t = zz + c.length - 0.5;
    return 0.5 * Math.log(2 * Math.PI) + (zz + 0.5) * Math.log(t) - t + Math.log(x);
  }

  function gammaSample(rng, shape) {
    if (shape < 1) {
      const u = Math.max(1e-12, rng());
      return gammaSample(rng, shape + 1) * Math.pow(u, 1 / shape);
    }
    const d = shape - 1 / 3;
    const c = 1 / Math.sqrt(9 * d);
    for (let guard = 0; guard < 64; guard++) {
      let x = 0;
      let v = 0;
      do {
        x = gauss(rng);
        v = 1 + c * x;
      } while (v <= 0);
      v = v * v * v;
      const u = rng();
      if (u < 1 - 0.0331 * x * x * x * x) return d * v;
      if (Math.log(Math.max(1e-12, u)) < 0.5 * x * x + d * (1 - v + Math.log(v))) return d * v;
    }
    return d;
  }

  function betaSample(rng, a, b) {
    const x = gammaSample(rng, a);
    const y = gammaSample(rng, b);
    const denom = x + y;
    return denom <= 0 ? 0.5 : x / denom;
  }

  function betaPdf(x, a, b) {
    if (x <= 0 || x >= 1) return 0;
    const lp =
      (a - 1) * Math.log(x) +
      (b - 1) * Math.log(1 - x) -
      (lnGamma(a) + lnGamma(b) - lnGamma(a + b));
    if (lp < -700) return 0;
    if (lp > 700) return Math.exp(700);
    return Math.exp(lp);
  }

  function fmtNum(x, digits, asPct) {
    if (!Number.isFinite(x)) return "—";
    if (asPct) return `${(100 * x).toFixed(1)}%`;
    if (digits <= 0) return `${Math.round(x)}`;
    return x.toFixed(digits);
  }

  function metric(name, est, se, truth, digits, asPct) {
    const d = digits === undefined ? 2 : digits;
    const pct = Boolean(asPct);
    if (truth === null || truth === undefined) {
      return {
        name,
        est: fmtNum(est, d, pct),
        se: se === null || se === undefined ? "—" : fmtNum(se, d, pct),
        truth: "—",
        close: null,
      };
    }
    const tol = Math.max(2.2 * (se || 0), Math.abs(truth) * 0.12 + 1e-6);
    const close = Number.isFinite(est) && Number.isFinite(truth) && Math.abs(est - truth) <= tol;
    return {
      name,
      est: fmtNum(est, d, pct),
      se: se === null || se === undefined ? "—" : fmtNum(se, d, pct),
      truth: fmtNum(truth, d, pct),
      close,
    };
  }

  function treeLeaves(node) {
    if (node.leaf !== undefined && node.leaf !== null) return [node.leaf];
    return treeLeaves(node.left).concat(treeLeaves(node.right));
  }

  class QuantLabEngine {
    constructor(seed = 20261226, warmupBars = 80) {
      this.PF_N = 96;
      this.N_ASSETS = 24;
      this.T_WIN = 72;
      this.HIST_LEN = 80;
      this.PRICE_LEN = 90;
      this.reset(seed, warmupBars);
    }

    static jumpShare(lam, jumpSig, diffSig) {
      const vj = lam * jumpSig * jumpSig;
      const vd = diffSig * diffSig;
      const denom = vj + vd;
      return denom <= 1e-12 ? 0 : vj / denom;
    }

    _buildTrueCov() {
      const n = this.N_ASSETS;
      const cov = Array.from({ length: n }, () => new Array(n).fill(0));
      const mktVar = (this.factorMktLoad * this.factorMkt) ** 2;
      const grpVar = this.factorGrp ** 2;
      const idioVar = this.factorIdio ** 2;
      for (let i = 0; i < n; i++) {
        const gi = (i / this.groupSize) | 0;
        for (let j = 0; j < n; j++) {
          const gj = (j / this.groupSize) | 0;
          let v = mktVar;
          if (gi === gj) v += grpVar;
          if (i === j) v += idioVar;
          cov[i][j] = v;
        }
      }
      return cov;
    }

    reset(seed = this.seed || 20261226, warmupBars = 80) {
      this.seed = seed | 0;
      this.rng = mulberry32(this.seed);
      this.bar = 0;
      this.refitFlash = 0;
      this._warm = false;

      // Shared latent vol + Merton jump truth
      this.pfV0 = 1.4;
      this.pfPhi = 0.92;
      this.pfSigmaV = 0.12;
      this.logVTrue = Math.log(this.pfV0);
      this.volTrue = this.pfV0;

      this.lamTrue = 0.068;
      this.diffTrue = 0.012;
      this.jumpMuTrue = -0.004;
      this.jumpSigTrue = 0.07;

      // M01: Particle Filter
      this.particles = Array.from({ length: this.PF_N }, () => [
        Math.log(this.pfV0) + gauss(this.rng) * 0.15,
        1 / this.PF_N,
      ]);
      this.pfEss = this.PF_N;
      this.volHat = this.pfV0;
      this.volSe = 0.1;
      this.ewmaVol = this.pfV0;
      this.pfRmse = 0.15;
      this.pfCover = 0.9;
      this.pfErrVsEwma = 0;
      this.pfHistMean = [];
      this.pfHistLo = [];
      this.pfHistHi = [];
      this.pfHistTrue = [];

      // M02: Merton Jumps
      this.price = 100;
      this.prices = [];
      this.rets = [];
      this.trueJumps = [];
      this.detectedJumps = [];
      this.lastJumped = false;
      this.lamHat = 0;
      this.lamSe = 0;
      this.diffHat = this.diffTrue;
      this.diffSe = 0.002;
      this.jumpSigHat = 0;
      this.jumpSigSe = 0.015;
      this.jumpShareVal = 0;
      this.trueJumpShare = QuantLabEngine.jumpShare(
        this.lamTrue,
        this.jumpSigTrue,
        this.diffTrue
      );

      // M03: Hierarchical Risk Parity
      this.nGroups = 4;
      this.groupSize = (this.N_ASSETS / this.nGroups) | 0;
      this.factorMkt = 0.01;
      this.factorMktLoad = 0.3;
      this.factorGrp = 0.014;
      this.factorIdio = 0.007;
      this.covTrue = this._buildTrueCov();
      this.returns = [];
      this.hrpLines = [];
      this.hrpWeights = [];
      this.hrpOrder = Array.from({ length: this.N_ASSETS }, (_, i) => i);
      this.hrpRisk = 0;
      this.eqRisk = 0;
      this.hrpRiskCut = 0;
      this.hrpTrueRisk = 0;
      this.eqTrueRisk = 0;
      this.hrpTrueCut = 0;

      // M04: Thompson Sampling
      this.arms = [
        { name: "DARK", trueP: 0.73, a: 2, b: 2, pulls: 0 },
        { name: "LIT", trueP: 0.55, a: 2, b: 2, pulls: 0 },
        { name: "MID", trueP: 0.48, a: 2, b: 2, pulls: 0 },
        { name: "RFQ", trueP: 0.4, a: 2, b: 2, pulls: 0 },
      ];
      this.orders = 0;
      this.bestOrders = 0;
      this.regretOurs = 0;
      this.regretHistOurs = [];
      this.regretHistRandom = [];

      for (let i = 0; i < Math.max(1, warmupBars); i++) this.step();
      this._warm = true;
      this._fitHrp();
    }

    refit() {
      const recent = this.rets.slice(-12);
      let estV = this.pfV0;
      if (recent.length) {
        const madSig = median(recent.map((r) => Math.abs(r))) / 0.6745;
        estV = clamp((madSig / Math.max(1e-6, this.diffTrue)) * this.pfV0, 0.45, 3.2);
      }
      const center = Math.log(estV);
      this.particles = Array.from({ length: this.PF_N }, () => [
        center + gauss(this.rng) * 0.14,
        1 / this.PF_N,
      ]);
      this.pfEss = this.PF_N;
      this.ewmaVol = estV;
      this.refitFlash = 8;
      this._fitHrp();
    }

    step() {
      this.bar += 1;
      if (this.refitFlash > 0) this.refitFlash -= 1;
      const diffRet = this._pushPriceAndJumps();
      this._pushParticleFilter(diffRet);
      this._pushReturns();
      this._pushThompson();
      if (this._warm && this.bar % 4 === 0) this._fitHrp();
    }

    _pushPriceAndJumps() {
      this.logVTrue =
        (1 - this.pfPhi) * Math.log(this.pfV0) +
        this.pfPhi * this.logVTrue +
        this.pfSigmaV * gauss(this.rng);
      this.volTrue = clamp(Math.exp(this.logVTrue), 0.45, 3.2);

      const sigmaT = this.diffTrue * (this.volTrue / this.pfV0);
      const diffRet = sigmaT * gauss(this.rng);

      let jumped = false;
      let jumpRet = 0;
      if (this.rng() < this.lamTrue) {
        jumpRet = this.jumpMuTrue + this.jumpSigTrue * gauss(this.rng);
        jumped = true;
      }

      const ret = diffRet + jumpRet;
      this.lastJumped = jumped;
      this.price *= Math.exp(ret);

      this.prices.push(this.price);
      this.rets.push(ret);
      this.trueJumps.push(jumped);
      if (this.prices.length > this.PRICE_LEN) {
        this.prices.shift();
        this.rets.shift();
        this.trueJumps.shift();
      }

      const win = this.rets.slice(-60);
      const nWin = win.length;
      if (nWin >= 5) {
        const medAbs = median(win.map((r) => Math.abs(r)));
        const sigmaMad = Math.max(1e-4, medAbs / 0.67448975);
        let thresh = 2.8 * sigmaMad;
        let calm = win.filter((r) => Math.abs(r) <= thresh);
        let jumps = win.filter((r) => Math.abs(r) > thresh);
        if (calm.length >= 4) {
          const diffEst = Math.sqrt(calm.reduce((s, r) => s + r * r, 0) / calm.length);
          thresh = 2.8 * Math.max(1e-4, diffEst);
          calm = win.filter((r) => Math.abs(r) <= thresh);
          jumps = win.filter((r) => Math.abs(r) > thresh);
        }
        this.diffHat = calm.length
          ? Math.sqrt(calm.reduce((s, r) => s + r * r, 0) / calm.length)
          : sigmaMad;
        this.diffSe = this.diffHat / Math.sqrt(Math.max(2, 2 * calm.length));
        this.lamHat = jumps.length / nWin;
        this.lamSe = Math.sqrt(Math.max(1e-6, (this.lamHat * (1 - this.lamHat)) / nWin));
        if (jumps.length) {
          this.jumpSigHat = Math.sqrt(jumps.reduce((s, r) => s + r * r, 0) / jumps.length);
          this.jumpSigSe = this.jumpSigHat / Math.sqrt(Math.max(1, 2 * jumps.length));
        } else {
          this.jumpSigHat = 0;
          this.jumpSigSe = 0;
        }
        this.jumpShareVal = QuantLabEngine.jumpShare(
          this.lamHat,
          this.jumpSigHat,
          this.diffHat
        );
        this.detectedJumps = this.rets.map((r) => Math.abs(r) > thresh);
      } else {
        this.detectedJumps = this.rets.map(() => false);
      }

      return diffRet;
    }

    _pushParticleFilter(diffRet) {
      const y = Math.abs(diffRet);
      const n = this.PF_N;
      const meanLogV = Math.log(this.pfV0);
      const logWeights = new Array(n);
      let maxLw = -Infinity;

      for (let i = 0; i < n; i++) {
        const p = this.particles[i];
        p[0] = (1 - this.pfPhi) * meanLogV + this.pfPhi * p[0] + this.pfSigmaV * gauss(this.rng);
        const vol = clamp(Math.exp(p[0]), 0.15, 6.0);
        p[0] = Math.log(vol);
        const scale = Math.max(1e-5, this.diffTrue * (vol / this.pfV0));
        const logLik = -0.5 * (y / scale) ** 2 - Math.log(scale);
        const lw = Math.log(Math.max(1e-300, p[1])) + logLik;
        logWeights[i] = lw;
        if (lw > maxLw) maxLw = lw;
      }

      let sumW = 0;
      const ws = new Array(n);
      for (let i = 0; i < n; i++) {
        const w = Math.exp(logWeights[i] - maxLw);
        ws[i] = w;
        sumW += w;
      }
      if (sumW <= 0 || !Number.isFinite(sumW)) {
        for (let i = 0; i < n; i++) this.particles[i][1] = 1 / n;
      } else {
        const invS = 1 / sumW;
        for (let i = 0; i < n; i++) this.particles[i][1] = ws[i] * invS;
      }

      let essDenom = 0;
      for (let i = 0; i < n; i++) essDenom += this.particles[i][1] ** 2;
      this.pfEss = 1 / Math.max(1e-12, essDenom);

      if (this.pfEss < n / 2) {
        const u0 = this.rng() / n;
        let cum = this.particles[0][1];
        let idx = 0;
        const nextP = new Array(n);
        for (let k = 0; k < n; k++) {
          const u = u0 + k / n;
          while (u > cum && idx < n - 1) {
            idx += 1;
            cum += this.particles[idx][1];
          }
          nextP[k] = [this.particles[idx][0], 1 / n];
        }
        this.particles = nextP;
      }

      const rows = this.particles
        .map((p) => [Math.exp(p[0]), p[1]])
        .sort((a, b) => a[0] - b[0]);
      let mean = 0;
      for (let i = 0; i < rows.length; i++) mean += rows[i][0] * rows[i][1];
      let vr = 0;
      let acc = 0;
      let lo = rows[0][0];
      let hi = rows[rows.length - 1][0];
      for (let i = 0; i < rows.length; i++) {
        const v = rows[i][0];
        const w = rows[i][1];
        vr += w * (v - mean) ** 2;
        const prev = acc;
        acc += w;
        if (prev < 0.05 && acc >= 0.05) lo = v;
        if (prev < 0.95 && acc >= 0.95) hi = v;
      }

      this.volHat = mean;
      this.volSe = Math.sqrt(Math.max(0, vr));
      this.pfHistMean.push(mean);
      this.pfHistLo.push(lo);
      this.pfHistHi.push(hi);
      this.pfHistTrue.push(this.volTrue);
      if (this.pfHistMean.length > this.HIST_LEN) {
        this.pfHistMean.shift();
        this.pfHistLo.shift();
        this.pfHistHi.shift();
        this.pfHistTrue.shift();
      }

      const covered = this.volTrue >= lo && this.volTrue <= hi ? 1 : 0;
      if (this.bar === 1) {
        this.pfCover = covered;
        this.pfRmse = Math.abs(mean - this.volTrue);
      } else {
        this.pfCover = 0.96 * this.pfCover + 0.04 * covered;
        this.pfRmse = Math.sqrt(
          0.96 * this.pfRmse * this.pfRmse + 0.04 * (mean - this.volTrue) ** 2
        );
      }

      const instVol = (y / Math.max(1e-6, this.diffTrue * Math.sqrt(2 / Math.PI))) * this.pfV0;
      this.ewmaVol = 0.9 * this.ewmaVol + 0.1 * instVol;
      this.pfErrVsEwma = (mean - this.ewmaVol) / Math.max(0.2, this.ewmaVol);
    }

    _pushReturns() {
      const fMkt = this.factorMkt * gauss(this.rng);
      const groups = Array.from({ length: this.nGroups }, () => this.factorGrp * gauss(this.rng));
      const row = new Array(this.N_ASSETS);
      for (let i = 0; i < this.N_ASSETS; i++) {
        const g = (i / this.groupSize) | 0;
        row[i] = this.factorMktLoad * fMkt + groups[g] + this.factorIdio * gauss(this.rng);
      }
      this.returns.push(row);
      if (this.returns.length > this.T_WIN) this.returns.shift();
    }

    _fitHrp() {
      const tLen = this.returns.length;
      if (tLen < 16) return;
      const n = this.N_ASSETS;

      const means = new Array(n).fill(0);
      for (const row of this.returns) for (let i = 0; i < n; i++) means[i] += row[i];
      for (let i = 0; i < n; i++) means[i] /= tLen;

      const stds = new Array(n).fill(0);
      for (const row of this.returns) {
        for (let i = 0; i < n; i++) {
          const d = row[i] - means[i];
          stds[i] += d * d;
        }
      }
      const invTm1 = 1 / Math.max(1, tLen - 1);
      for (let i = 0; i < n; i++) stds[i] = Math.sqrt(stds[i] * invTm1) || 1e-4;

      const cov = Array.from({ length: n }, () => new Array(n).fill(0));
      const corr = Array.from({ length: n }, () => new Array(n).fill(0));
      for (const row of this.returns) {
        for (let i = 0; i < n; i++) {
          const di = row[i] - means[i];
          for (let j = i; j < n; j++) cov[i][j] += di * (row[j] - means[j]);
        }
      }
      for (let i = 0; i < n; i++) {
        for (let j = i; j < n; j++) {
          const cv = cov[i][j] * invTm1;
          cov[i][j] = cov[j][i] = cv;
          const rv = clamp(cv / (stds[i] * stds[j]), -1, 1);
          corr[i][j] = corr[j][i] = rv;
        }
        corr[i][i] = 1;
      }

      const dist = Array.from({ length: n }, (_, i) =>
        Array.from({ length: n }, (_, j) =>
          i === j ? 0 : Math.sqrt(clamp(0.5 * (1 - corr[i][j]), 0, 1))
        )
      );

      const nodes = Array.from({ length: n }, (_, i) => ({ dist: 0, leaf: i }));
      const sizes = new Array(n).fill(1);
      const alive = new Array(n).fill(true);
      let remaining = n;

      while (remaining > 1) {
        let bi = 0;
        let bj = 1;
        let bd = Infinity;
        for (let i = 0; i < nodes.length; i++) {
          if (!alive[i]) continue;
          for (let j = i + 1; j < nodes.length; j++) {
            if (!alive[j]) continue;
            if (dist[i][j] < bd) {
              bd = dist[i][j];
              bi = i;
              bj = j;
            }
          }
        }
        const id = nodes.length;
        nodes.push({ dist: bd, left: nodes[bi], right: nodes[bj] });
        const si = sizes[bi];
        const sj = sizes[bj];
        const newRow = new Array(id + 1);
        for (let k = 0; k < id; k++) {
          const merged =
            !alive[k] || k === bi || k === bj
              ? Infinity
              : (si * dist[bi][k] + sj * dist[bj][k]) / (si + sj);
          newRow[k] = merged;
          dist[k].push(merged);
        }
        newRow[id] = 0;
        dist.push(newRow);
        sizes.push(si + sj);
        alive[bi] = false;
        alive[bj] = false;
        alive.push(true);
        remaining -= 1;
      }

      const root = nodes[nodes.length - 1];
      const lines = [];
      const order = [];
      let cursor = 0;
      const layout = (node) => {
        if (node.leaf !== undefined && node.leaf !== null) {
          const x = cursor++;
          order.push(node.leaf);
          return x;
        }
        const xl = layout(node.left);
        const xr = layout(node.right);
        const y = node.dist;
        lines.push({ x1: xl, y1: node.left.dist, x2: xl, y2: y });
        lines.push({ x1: xr, y1: node.right.dist, x2: xr, y2: y });
        lines.push({ x1: xl, y1: y, x2: xr, y2: y });
        return 0.5 * (xl + xr);
      };
      layout(root);

      const clusterVar = (idxs) => {
        const iv = idxs.map((i) => 1 / Math.max(1e-10, cov[i][i]));
        const s = iv.reduce((a, b) => a + b, 0);
        const w = iv.map((v) => v / s);
        let total = 0;
        for (let a = 0; a < idxs.length; a++) {
          for (let b = 0; b < idxs.length; b++) {
            total += w[a] * w[b] * cov[idxs[a]][idxs[b]];
          }
        }
        return total;
      };

      const weights = new Array(n).fill(0);
      const alloc = (node, mass) => {
        if (node.leaf !== undefined && node.leaf !== null) {
          weights[node.leaf] = mass;
          return;
        }
        const vl = clusterVar(treeLeaves(node.left));
        const vr = clusterVar(treeLeaves(node.right));
        const alpha = 1 - vl / Math.max(1e-10, vl + vr);
        alloc(node.left, mass * alpha);
        alloc(node.right, mass * (1 - alpha));
      };
      alloc(root, 1);

      const portVar = (w, mat) => {
        let v = 0;
        for (let i = 0; i < n; i++) {
          for (let j = 0; j < n; j++) v += w[i] * w[j] * mat[i][j];
        }
        return v;
      };

      const eq = new Array(n).fill(1 / n);
      this.eqRisk = portVar(eq, cov);
      this.hrpRisk = portVar(weights, cov);
      this.hrpRiskCut = (this.hrpRisk - this.eqRisk) / Math.max(1e-10, this.eqRisk);

      this.eqTrueRisk = portVar(eq, this.covTrue);
      this.hrpTrueRisk = portVar(weights, this.covTrue);
      this.hrpTrueCut = (this.hrpTrueRisk - this.eqTrueRisk) / Math.max(1e-10, this.eqTrueRisk);

      this.hrpLines = lines;
      this.hrpOrder = order;
      this.hrpWeights = order.map((i) => weights[i]);
    }

    _pushThompson() {
      const draws = this.arms.map((arm) => betaSample(this.rng, arm.a, arm.b));
      let pick = 0;
      for (let i = 1; i < draws.length; i++) if (draws[i] > draws[pick]) pick = i;

      const arm = this.arms[pick];
      const win = this.rng() < arm.trueP;
      if (win) arm.a += 1;
      else arm.b += 1;
      arm.pulls += 1;

      this.orders += 1;
      const bestP = Math.max(...this.arms.map((a) => a.trueP));
      if (arm.trueP === bestP) this.bestOrders += 1;

      this.regretOurs += bestP - arm.trueP;
      const avgP = this.arms.reduce((s, a) => s + a.trueP, 0) / this.arms.length;
      const regretRand = this.orders * (bestP - avgP);
      this.regretHistOurs.push(this.regretOurs);
      this.regretHistRandom.push(regretRand);
      if (this.regretHistOurs.length > this.HIST_LEN) {
        this.regretHistOurs.shift();
        this.regretHistRandom.shift();
      }
    }

    snapshot() {
      const xs = Array.from({ length: 39 }, (_, i) => (i + 1) / 40);
      const densities = this.arms.map((arm) => xs.map((x) => betaPdf(x, arm.a, arm.b)));
      const armMeans = this.arms.map((arm) => arm.a / (arm.a + arm.b));
      const armSes = this.arms.map((arm) => {
        const s = arm.a + arm.b;
        return Math.sqrt((arm.a * arm.b) / (s * s * (s + 1)));
      });
      let leadIdx = 0;
      for (let i = 1; i < armMeans.length; i++) if (armMeans[i] > armMeans[leadIdx]) leadIdx = i;
      const leadName = this.arms[leadIdx].name;
      const bestShare = this.orders > 0 ? this.bestOrders / this.orders : 0;
      const avgP = this.arms.reduce((s, a) => s + a.trueP, 0) / this.arms.length;
      const bestP = Math.max(...this.arms.map((a) => a.trueP));
      const regretRandom = this.orders * (bestP - avgP);

      const status = this.refitFlash > 0 ? "REFIT" : this.lastJumped ? "JUMP" : "LIVE";
      const varScale = 1e4;
      const hrpVarBp2 = this.hrpRisk * varScale;
      const hrpTrueBp2 = this.hrpTrueRisk * varScale;
      const eqTrueBp2 = this.eqTrueRisk * varScale;

      let tp = 0;
      let totalTj = 0;
      let totalDj = 0;
      for (let i = 0; i < this.trueJumps.length; i++) {
        if (this.trueJumps[i]) totalTj += 1;
        if (this.detectedJumps[i]) totalDj += 1;
        if (this.trueJumps[i] && this.detectedJumps[i]) tp += 1;
      }

      return {
        seed: this.seed,
        bar: this.bar,
        refit: this.refitFlash,
        status,
        header: {
          volMultiple: this.volHat / this.pfV0,
          jumpShare: this.jumpShareVal,
          riskCut: this.hrpRiskCut,
          bestShare,
        },
        pf: {
          metrics: [
            metric("volatility", this.volHat, this.volSe, this.volTrue, 2),
            metric("RMSE", this.pfRmse, null, 0, 2),
            metric("90% cover", this.pfCover, 0.05, 0.9, 1, true),
            metric("ESS", this.pfEss, null, this.PF_N, 0),
          ],
          output: `hidden vol ${this.volHat.toFixed(2)} vs true ${this.volTrue.toFixed(2)} · EWMA ${this.ewmaVol.toFixed(2)} (${this.pfErrVsEwma >= 0 ? "+" : ""}${(100 * this.pfErrVsEwma).toFixed(1)}%)`,
          mean: this.pfHistMean.slice(),
          lo: this.pfHistLo.slice(),
          hi: this.pfHistHi.slice(),
          truth: this.pfHistTrue.slice(),
          particles: this.particles.map((p) => Math.exp(p[0])),
          vol: this.volHat,
          volTrue: this.volTrue,
          ess: this.pfEss,
        },
        merton: {
          metrics: [
            metric("intensity λ", this.lamHat, this.lamSe, this.lamTrue, 3),
            metric("diffusive σ", this.diffHat, this.diffSe, this.diffTrue, 3),
            metric("jump size", this.jumpSigHat, this.jumpSigSe, this.jumpSigTrue, 3),
            metric("jump var", this.jumpShareVal, null, this.trueJumpShare, 1, true),
          ],
          output: `detected ${tp}/${totalTj} true jumps (${totalDj} flagged) · ${(100 * this.jumpShareVal).toFixed(1)}% of variance in jumps`,
          price: this.prices.slice(),
          rets: this.rets.slice(),
          jumps: this.detectedJumps.slice(),
          trueJumps: this.trueJumps.slice(),
        },
        hrp: {
          metrics: [
            metric("risk vs EW", this.hrpRiskCut, 0.04, this.hrpTrueCut, 1, true),
            metric("HRP var (bp²)", hrpVarBp2, hrpVarBp2 * 0.12, hrpTrueBp2, 2),
            metric("EW var (bp²)", this.eqRisk * varScale, null, eqTrueBp2, 2),
            metric("assets", this.N_ASSETS, null, this.N_ASSETS, 0),
          ],
          output: `sample risk ${this.hrpRiskCut >= 0 ? "+" : ""}${(100 * this.hrpRiskCut).toFixed(1)}% vs EW · true-Σ ${this.hrpTrueCut >= 0 ? "+" : ""}${(100 * this.hrpTrueCut).toFixed(1)}% · no leverage`,
          lines: this.hrpLines.slice(),
          weights: this.hrpWeights.slice(),
          order: this.hrpOrder.slice(),
          riskCut: this.hrpRiskCut,
        },
        thompson: {
          metrics: this.arms.map((arm, i) =>
            metric(`${arm.name} fill`, armMeans[i], armSes[i], arm.trueP, 2)
          ),
          output: `${leadName} leads · ${(100 * bestShare).toFixed(1)}% best-venue share · regret ${this.regretOurs.toFixed(1)} vs ${regretRandom.toFixed(1)} random`,
          names: this.arms.map((a) => a.name),
          pulls: this.arms.map((a) => a.pulls),
          means: armMeans,
          trueP: this.arms.map((a) => a.trueP),
          densities,
          regret: this.regretHistOurs.slice(),
          regretRandomHist: this.regretHistRandom.slice(),
          share: bestShare,
          lead: leadName,
          orders: this.orders,
          regretOurs: this.regretOurs,
          regretRandom,
        },
      };
    }
  }

  global.QuantLabEngine = QuantLabEngine;
  if (typeof module !== "undefined" && module.exports) {
    module.exports = { QuantLabEngine };
  }
})(typeof window !== "undefined" ? window : globalThis);
