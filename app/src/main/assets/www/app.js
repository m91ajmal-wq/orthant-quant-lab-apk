/* Offline UI controller + Canvas renderers for Android WebView APK. */

(function () {
  "use strict";

  const PALETTE = {
    void: "#04070b",
    line: "#163246",
    ink: "#d7f3fb",
    mist: "#7f9aaa",
    signal: "#3ddef5",
    good: "#3ee08a",
    warn: "#e7b34a",
    bad: "#ff5d73",
  };

  const SPEEDS = [1, 2, 4];
  const BASE_MS = 650;

  const engine = new window.QuantLabEngine(20261226, 80);
  let paused = false;
  let speed = 1;
  let timer = null;
  let latest = null;

  const $ = (id) => document.getElementById(id);

  function fmtPct(v) {
    return Number.isFinite(v) ? `${(100 * v).toFixed(1)}%` : "—";
  }

  function renderMetrics(tbodyId, rows) {
    const tbody = $(tbodyId);
    if (!tbody || !Array.isArray(rows)) return;
    tbody.innerHTML = rows
      .map((r) => {
        let mark = "";
        if (r.close === true) mark = `<span class="mark-ok" title="Within tolerance">✓</span>`;
        else if (r.close === false) mark = `<span class="mark-off" title="Outside tolerance">•</span>`;
        return (
          `<tr>` +
          `<td>${r.name}</td>` +
          `<td class="num est">${r.est}</td>` +
          `<td class="num se">${r.se}</td>` +
          `<td class="num truth">${r.truth}${mark}</td>` +
          `</tr>`
        );
      })
      .join("");
  }

  function prepCanvas(canvasId) {
    const canvas = $(canvasId);
    if (!canvas) return null;
    const w = canvas.clientWidth;
    const h = canvas.clientHeight;
    if (w < 4 || h < 4) return null;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const W = Math.floor(w * dpr);
    const H = Math.floor(h * dpr);
    if (canvas.width !== W || canvas.height !== H) {
      canvas.width = W;
      canvas.height = H;
    }
    const ctx = canvas.getContext("2d");
    if (!ctx) return null;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    return { ctx, w, h };
  }

  function drawFrame(ctx, w, h) {
    ctx.strokeStyle = PALETTE.line;
    ctx.lineWidth = 1;
    ctx.strokeRect(0.5, 0.5, w - 1, h - 1);
    ctx.save();
    ctx.globalAlpha = 0.35;
    ctx.beginPath();
    for (let i = 1; i < 4; i++) {
      const y = (h * i) / 4;
      ctx.moveTo(0, y);
      ctx.lineTo(w, y);
    }
    ctx.stroke();
    ctx.restore();
  }

  function drawSeries(ctx, values, x0, x1, y0, y1, min, max) {
    const span = max - min || 1;
    const n = values.length;
    ctx.beginPath();
    for (let i = 0; i < n; i++) {
      const x = x0 + (i / Math.max(1, n - 1)) * (x1 - x0);
      const y = y1 - ((values[i] - min) / span) * (y1 - y0);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
  }

  function drawPF(data) {
    const p = prepCanvas("canvas-pf");
    if (!p || !data || !data.mean || data.mean.length < 2) return;
    const { ctx, w, h } = p;
    drawFrame(ctx, w, h);

    const all = data.mean.concat(data.lo, data.hi, data.truth || [], data.particles || []);
    const min = Math.min(...all);
    const max = Math.max(...all);
    const pad = 8;
    const plotRight = w - 26;
    const span = max - min || 1;
    const xOf = (i, n) => pad + (i / Math.max(1, n - 1)) * (plotRight - pad);
    const yOf = (v) => h - pad - ((v - min) / span) * (h - pad * 2);

    ctx.save();
    ctx.fillStyle = PALETTE.signal;
    ctx.globalAlpha = 0.16;
    ctx.beginPath();
    for (let i = 0; i < data.lo.length; i++) {
      const x = xOf(i, data.lo.length);
      const y = yOf(data.lo[i]);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    for (let i = data.hi.length - 1; i >= 0; i--) ctx.lineTo(xOf(i, data.hi.length), yOf(data.hi[i]));
    ctx.closePath();
    ctx.fill();
    ctx.restore();

    if (data.truth && data.truth.length > 1) {
      ctx.save();
      ctx.strokeStyle = PALETTE.warn;
      ctx.lineWidth = 1.25;
      ctx.setLineDash([4, 3]);
      drawSeries(ctx, data.truth, pad, plotRight, pad, h - pad, min, max);
      ctx.stroke();
      ctx.restore();
    }

    ctx.strokeStyle = PALETTE.good;
    ctx.lineWidth = 1.6;
    drawSeries(ctx, data.mean, pad, plotRight, pad, h - pad, min, max);
    ctx.stroke();

    ctx.save();
    ctx.fillStyle = PALETTE.signal;
    ctx.globalAlpha = 0.45;
    (data.particles || []).forEach((v) => ctx.fillRect(plotRight + 5, yOf(v), 14, 1.4));
    ctx.restore();
  }

  function drawMerton(data) {
    const p = prepCanvas("canvas-merton");
    if (!p || !data || !data.price || data.price.length < 2) return;
    const { ctx, w, h } = p;
    drawFrame(ctx, w, h);

    const split = Math.floor(w * 0.72);
    const pad = 8;
    const price = data.price;
    const min = Math.min(...price);
    const max = Math.max(...price);
    const xOf = (i) => pad + (i / Math.max(1, price.length - 1)) * (split - 6 - pad);

    ctx.save();
    for (let i = 0; i < price.length; i++) {
      if (data.jumps && data.jumps[i]) {
        const x = xOf(i);
        ctx.strokeStyle = PALETTE.warn;
        ctx.globalAlpha = 0.75;
        ctx.beginPath();
        ctx.moveTo(x, pad);
        ctx.lineTo(x, h - pad);
        ctx.stroke();
      }
      if (data.trueJumps && data.trueJumps[i]) {
        ctx.fillStyle = PALETTE.bad;
        ctx.globalAlpha = 0.95;
        ctx.fillRect(xOf(i) - 2, 2, 4, 5);
      }
    }
    ctx.restore();

    ctx.strokeStyle = PALETTE.signal;
    ctx.lineWidth = 1.4;
    drawSeries(ctx, price, pad, split - 6, pad, h - pad, min, max);
    ctx.stroke();

    const rets = data.rets || [];
    if (!rets.length) return;
    const bins = 12;
    const lo = Math.min(...rets);
    const hi = Math.max(...rets);
    const counts = new Array(bins).fill(0);
    for (const r of rets) {
      const b = Math.min(bins - 1, Math.max(0, Math.floor(((r - lo) / (hi - lo || 1)) * bins)));
      counts[b] += 1;
    }
    const maxC = Math.max(...counts, 1);
    const bw = (w - split - 10) / bins;
    ctx.save();
    ctx.globalAlpha = 0.85;
    counts.forEach((c, i) => {
      const bh = ((h - 16) * c) / maxC;
      ctx.fillStyle = i < bins * 0.2 || i > bins * 0.75 ? PALETTE.warn : PALETTE.good;
      ctx.fillRect(split + 4 + i * bw, h - 8 - bh, Math.max(1, bw - 1), bh);
    });
    ctx.restore();
  }

  function drawHRP(data) {
    const p = prepCanvas("canvas-hrp");
    if (!p || !data || !data.lines || !data.lines.length || !data.weights || !data.weights.length) return;
    const { ctx, w, h } = p;
    drawFrame(ctx, w, h);

    const n = data.weights.length;
    const maxD = Math.max(...data.lines.map((l) => Math.max(l.y1, l.y2)), 0.01);
    const top = h * 0.62;
    const xOf = (x) => 10 + (x / Math.max(1, n - 1)) * (w - 20);
    const yOf = (y) => 10 + (1 - y / maxD) * (top - 14);

    ctx.strokeStyle = PALETTE.signal;
    ctx.lineWidth = 1.05;
    ctx.beginPath();
    for (const l of data.lines) {
      ctx.moveTo(xOf(l.x1), yOf(l.y1));
      ctx.lineTo(xOf(l.x2), yOf(l.y2));
    }
    ctx.stroke();

    ctx.strokeStyle = PALETTE.line;
    ctx.beginPath();
    ctx.moveTo(6, top + 2);
    ctx.lineTo(w - 6, top + 2);
    ctx.stroke();

    const maxW = Math.max(...data.weights, 1e-6);
    const barW = Math.max(2, Math.min(8, (w - 24) / n - 1.5));
    ctx.save();
    ctx.fillStyle = PALETTE.good;
    ctx.globalAlpha = 0.88;
    data.weights.forEach((wt, i) => {
      const bh = (wt / maxW) * (h - top - 14);
      ctx.fillRect(xOf(i) - barW / 2, h - 7 - bh, barW, bh);
    });
    ctx.restore();
  }

  function drawThompson(data) {
    const p = prepCanvas("canvas-thompson");
    if (!p || !data || !data.densities || !data.densities.length) return;
    const { ctx, w, h } = p;
    drawFrame(ctx, w, h);

    const colors = [PALETTE.good, PALETTE.signal, PALETTE.warn, PALETTE.bad];
    const maxD = Math.max(...data.densities.flat(), 1e-6);
    const top = h * 0.68;

    data.densities.forEach((ys, k) => {
      ctx.strokeStyle = colors[k] || PALETTE.signal;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ys.forEach((v, i) => {
        const x = 10 + (i / Math.max(1, ys.length - 1)) * (w - 20);
        const y = top - (v / maxD) * (top - 10);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();

      if (data.trueP && Number.isFinite(data.trueP[k])) {
        const tx = 10 + data.trueP[k] * (w - 20);
        ctx.save();
        ctx.strokeStyle = colors[k] || PALETTE.signal;
        ctx.globalAlpha = 0.55;
        ctx.setLineDash([2, 2]);
        ctx.beginPath();
        ctx.moveTo(tx, 8);
        ctx.lineTo(tx, top);
        ctx.stroke();
        ctx.restore();
      }
    });

    const rOurs = data.regret || [];
    const rRand = data.regretRandomHist || [];
    if (rOurs.length > 1) {
      const both = rOurs.concat(rRand);
      const rMin = Math.min(...both);
      const rMax = Math.max(...both, rMin + 1);
      if (rRand.length > 1) {
        ctx.save();
        ctx.strokeStyle = PALETTE.mist;
        ctx.globalAlpha = 0.5;
        ctx.setLineDash([3, 3]);
        drawSeries(ctx, rRand, 10, w - 10, top + 7, h - 7, rMin, rMax);
        ctx.stroke();
        ctx.restore();
      }
      ctx.strokeStyle = PALETTE.ink;
      ctx.lineWidth = 1.3;
      drawSeries(ctx, rOurs, 10, w - 10, top + 7, h - 7, rMin, rMax);
      ctx.stroke();
    }
  }

  function redrawAll() {
    if (!latest) return;
    drawPF(latest.pf);
    drawMerton(latest.merton);
    drawHRP(latest.hrp);
    drawThompson(latest.thompson);
  }

  function render() {
    const snap = engine.snapshot();
    latest = snap;

    $("bar-readout").textContent = `BAR ${snap.bar}`;
    $("seed-readout").textContent = `SEED ${snap.seed}`;

    const st = $("status-badge");
    st.textContent = paused ? "PAUSED" : snap.status;
    st.className = "badge " + (paused || snap.status === "JUMP" ? "badge-warn" : "badge-live");

    const pauseBtn = $("btn-pause");
    pauseBtn.textContent = paused ? "RESUME" : "PAUSE";
    pauseBtn.classList.toggle("btn-paused", paused);
    $("btn-speed").textContent = `SPEED ${speed}×`;

    $("kpi-vol").textContent = `${snap.header.volMultiple.toFixed(2)}×`;
    $("kpi-jump").textContent = fmtPct(snap.header.jumpShare);
    const rc = snap.header.riskCut;
    $("kpi-hrp").textContent = `${rc >= 0 ? "+" : ""}${(100 * rc).toFixed(1)}%`;
    $("kpi-bandit").textContent = fmtPct(snap.header.bestShare);

    const mPanel = $("panel-merton");
    const mTag = $("tag-merton");
    if (snap.status === "JUMP") {
      mPanel.classList.add("is-jump");
      mTag.textContent = "JUMP";
      mTag.className = "panel-tag tag-jump";
    } else {
      mPanel.classList.remove("is-jump");
      mTag.textContent = "LIVE";
      mTag.className = "panel-tag tag-live";
    }

    renderMetrics("metrics-pf", snap.pf.metrics);
    $("output-pf").textContent = snap.pf.output;

    renderMetrics("metrics-merton", snap.merton.metrics);
    $("output-merton").textContent = snap.merton.output;

    renderMetrics("metrics-hrp", snap.hrp.metrics);
    $("output-hrp").textContent = snap.hrp.output;

    renderMetrics("metrics-thompson", snap.thompson.metrics);
    $("output-thompson").textContent = snap.thompson.output;

    redrawAll();
  }

  function restartLoop() {
    if (timer) clearInterval(timer);
    timer = setInterval(() => {
      if (paused) return;
      engine.step();
      render();
    }, BASE_MS / speed);
  }

  $("btn-pause").addEventListener("click", () => {
    paused = !paused;
    render();
  });
  $("btn-step").addEventListener("click", () => {
    engine.step();
    render();
  });
  $("btn-speed").addEventListener("click", () => {
    const idx = SPEEDS.indexOf(speed);
    speed = SPEEDS[(idx + 1) % SPEEDS.length];
    restartLoop();
    render();
  });
  $("btn-refit").addEventListener("click", () => {
    engine.refit();
    render();
  });
  $("btn-reset").addEventListener("click", () => {
    engine.reset(engine.seed + 1, 80);
    render();
  });

  window.addEventListener("resize", redrawAll);

  render();
  restartLoop();
})();
