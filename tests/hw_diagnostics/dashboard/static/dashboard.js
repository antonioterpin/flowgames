"use strict";

const LAYOUT = window.DASHBOARD_LAYOUT || {};
const POLL_MS = 1000 / (LAYOUT.poll_hz || 10);
const WINDOW_S = LAYOUT.window_seconds || 20;
const C_CMD = "#2563eb"; // commanded / torque
const C_FB = "#d97706"; // feedback

// ---- motor controls: debounced POST on input ----------------------------
function sendCommand(card) {
  const { actuator, motor } = card.dataset;
  fetch(`/api/actuators/${actuator}/${motor}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      bias: parseFloat(card.querySelector(".in-bias").value) || 0,
      amplitude: parseFloat(card.querySelector(".in-amp").value) || 0,
      freq_hz: parseFloat(card.querySelector(".in-freq").value) || 0,
    }),
  });
}

function wireMotors() {
  document.querySelectorAll(".motor-card").forEach((card) => {
    let timer = null;
    card.querySelectorAll("input").forEach((inp) =>
      inp.addEventListener("input", () => {
        clearTimeout(timer);
        timer = setTimeout(() => sendCommand(card), 150);
      })
    );
  });
}

function wireStop() {
  const btn = document.getElementById("stop-all");
  if (!btn) return;
  btn.addEventListener("click", () => {
    fetch("/api/stop", { method: "POST" });
    document
      .querySelectorAll(".motor-card input")
      .forEach((inp) => (inp.value = "0"));
  });
}

function applyStatus(status) {
  document.querySelectorAll("[data-status]").forEach((el) => {
    const raw = status[el.dataset.status] || "off";
    el.classList.remove("ok", "warn", "err");
    if (raw === "ok") {
      el.classList.add("ok");
      el.textContent = "online";
    } else if (raw.startsWith("warn")) {
      el.classList.add("warn");
      el.textContent = raw.replace(/^warn:\s*/, "");
    } else if (raw.startsWith("error")) {
      el.classList.add("err");
      el.textContent = raw.replace(/^error:\s*/, "");
    } else {
      el.textContent = raw;
    }
  });
}

function applyRates(rates) {
  document.querySelectorAll("[data-hz]").forEach((el) => {
    const hz = rates[el.dataset.hz];
    if (hz == null) {
      el.textContent = "";
      return;
    }
    el.textContent = (hz >= 10 ? hz.toFixed(0) : hz.toFixed(1)) + " Hz";
  });
}

// Round "nice" axis step (1/2/5 x 10^k) giving ~targetTicks divisions.
function niceStep(range, targetTicks) {
  if (!(range > 0)) return 1;
  const raw = range / targetTicks;
  const mag = Math.pow(10, Math.floor(Math.log10(raw)));
  const norm = raw / mag;
  const step = norm < 1.5 ? 1 : norm < 3 ? 2 : norm < 7 ? 5 : 10;
  return step * mag;
}

// ---- generic sliding-window line plot ------------------------------------
// series: [{ color, pts: [[t, v], ...] }]
function drawPlot(canvas, series, now) {
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth || 320;
  const h = canvas.clientHeight || 160;
  canvas.width = w * dpr;
  canvas.height = h * dpr;
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);

  const pad = { l: 48, r: 10, t: 10, b: 16 };
  const x0 = now - WINDOW_S;

  let lo = Infinity;
  let hi = -Infinity;
  series.forEach((s) =>
    s.pts.forEach(([t, v]) => {
      if (t < x0 || v == null || Number.isNaN(v)) return;
      lo = Math.min(lo, v);
      hi = Math.max(hi, v);
    })
  );
  if (!isFinite(lo)) {
    lo = -1;
    hi = 1;
  }
  if (hi - lo < 1e-6) {
    lo -= 0.5;
    hi += 0.5;
  }
  const m = (hi - lo) * 0.12;
  lo -= m;
  hi += m;

  const sx = (t) => pad.l + ((t - x0) / WINDOW_S) * (w - pad.l - pad.r);
  const sy = (v) => h - pad.b - ((v - lo) / (hi - lo)) * (h - pad.t - pad.b);

  ctx.strokeStyle = "#e6e8ec";
  ctx.fillStyle = "#94a3b8";
  ctx.font = "10px ui-monospace, Menlo, monospace";
  ctx.lineWidth = 1;
  const step = niceStep(hi - lo, 4);
  const decimals = Math.max(0, -Math.floor(Math.log10(step)));
  for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-6; v += step) {
    const y = sy(v);
    ctx.beginPath();
    ctx.moveTo(pad.l, y);
    ctx.lineTo(w - pad.r, y);
    ctx.stroke();
    let lbl = v.toFixed(decimals);
    if (parseFloat(lbl) === 0) lbl = (0).toFixed(decimals); // avoid "-0.00"
    ctx.fillText(lbl, 4, y + 3);
  }
  if (lo < 0 && hi > 0) {
    ctx.strokeStyle = "#cbd5e1";
    ctx.beginPath();
    ctx.moveTo(pad.l, sy(0));
    ctx.lineTo(w - pad.r, sy(0));
    ctx.stroke();
  }

  series.forEach((s) => {
    ctx.strokeStyle = s.color;
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    let started = false;
    s.pts.forEach(([t, v]) => {
      if (t < x0 || v == null || Number.isNaN(v)) {
        started = false;
        return;
      }
      const px = sx(t);
      const py = sy(v);
      started ? ctx.lineTo(px, py) : ctx.moveTo(px, py);
      started = true;
    });
    ctx.stroke();
  });
}

function lastVal(pts, idx) {
  for (let i = pts.length - 1; i >= 0; i--) {
    const v = pts[i][idx];
    if (v != null && !Number.isNaN(v)) return v;
  }
  return NaN;
}

function renderTorque(torque, now) {
  document.querySelectorAll(".plot-card[data-torque]").forEach((card) => {
    const pts = torque[card.dataset.torque] || [];
    drawPlot(card.querySelector(".torque-plot"), [{ color: C_CMD, pts }], now);
    const last = lastVal(pts, 1);
    card.querySelector(".plot-readout").innerHTML = `<b>${
      Number.isNaN(last) ? "—" : last.toFixed(4)
    }</b> N·m`;
  });
}

function renderMotors(motors, now) {
  document.querySelectorAll(".motor-card").forEach((card) => {
    const hist = motors[`${card.dataset.actuator}/${card.dataset.motor}`] || [];
    const showFb = card.dataset.feedback !== "0";
    const series = [{ color: C_CMD, pts: hist.map(([t, c]) => [t, c]) }];
    if (showFb) {
      series.push({ color: C_FB, pts: hist.map(([t, , f]) => [t, f]) });
    }
    drawPlot(card.querySelector(".motor-plot"), series, now);
    const lc = lastVal(hist, 1);
    card.querySelector(".fb-target").textContent = Number.isNaN(lc)
      ? "—"
      : lc.toFixed(1);
    const fbEl = card.querySelector(".fb-value");
    if (showFb && fbEl) {
      const lf = lastVal(hist, 2);
      fbEl.textContent = Number.isNaN(lf) ? "—" : lf.toFixed(1);
    }
  });
}

function applyMotorMax(motorMax) {
  document.querySelectorAll(".motor-card").forEach((card) => {
    const mx = motorMax[`${card.dataset.actuator}/${card.dataset.motor}`];
    if (mx == null) return;
    card.querySelector(".max-rpm").textContent = `±${mx.toFixed(0)}`;
    const bias = card.querySelector(".in-bias");
    const amp = card.querySelector(".in-amp");
    bias.min = -mx;
    bias.max = mx;
    amp.max = mx;
  });
}

async function poll() {
  try {
    const data = await (await fetch("/api/state")).json();
    applyStatus(data.status || {});
    applyRates(data.rates || {});
    renderTorque(data.torque || {}, data.now || 0);
    renderMotors(data.motors || {}, data.now || 0);
    applyMotorMax(data.motor_max || {});
  } catch (e) {
    /* transient: keep polling */
  }
  document.getElementById("clock").textContent =
    new Date().toLocaleTimeString();
}

wireMotors();
wireStop();
poll();
setInterval(poll, POLL_MS);
