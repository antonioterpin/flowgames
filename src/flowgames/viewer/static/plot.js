"use strict";

// Shared sliding-window canvas plotting for the FlowGames viewer and the
// hardware diagnostic dashboard. Canonical copy lives with the viewer; the
// dashboard serves it from the flowgames.viewer package. Exposed as globals
// (window.niceStep / drawPlot / lastVal) since neither page uses ES modules.

// Round "nice" axis step (1/2/5 x 10^k) giving ~targetTicks divisions.
function niceStep(range, targetTicks) {
    if (!(range > 0)) return 1;
    const raw = range / targetTicks;
    const mag = Math.pow(10, Math.floor(Math.log10(raw)));
    const norm = raw / mag;
    const step = norm < 1.5 ? 1 : norm < 3 ? 2 : norm < 7 ? 5 : 10;
    return step * mag;
}

// Generic sliding-window line plot.
//   series:   [{ color, pts: [[t, v], ...] }]
//   now:      current time on the same clock as the pts' t
//   windowS:  seconds of history to show (x-axis span)
function drawPlot(canvas, series, now, windowS) {
    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth || 320;
    const h = canvas.clientHeight || 160;
    canvas.width = w * dpr;
    canvas.height = h * dpr;
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    const pad = { l: 48, r: 10, t: 10, b: 16 };
    const x0 = now - windowS;

    let lo = Infinity;
    let hi = -Infinity;
    series.forEach((s) =>
        s.pts.forEach(([t, v]) => {
            if (t < x0 || v == null || Number.isNaN(v)) return;
            lo = Math.min(lo, v);
            hi = Math.max(hi, v);
        }),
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

    const sx = (t) => pad.l + ((t - x0) / windowS) * (w - pad.l - pad.r);
    const sy = (v) => h - pad.b - ((v - lo) / (hi - lo)) * (h - pad.t - pad.b);

    ctx.strokeStyle = "#e6e8ec";
    ctx.fillStyle = "#94a3b8";
    ctx.font = "10px ui-monospace, Menlo, monospace";
    ctx.lineWidth = 1;
    const step = niceStep(hi - lo, 4);
    const decimals = Math.max(0, -Math.floor(Math.log10(step)));
    for (
        let v = Math.ceil(lo / step) * step;
        v <= hi + step * 1e-6;
        v += step
    ) {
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

// Most recent finite value in column `idx` of a [[t, v0, v1, ...]] series.
function lastVal(pts, idx = 1) {
    for (let i = pts.length - 1; i >= 0; i--) {
        const v = pts[i][idx];
        if (v != null && !Number.isNaN(v)) return v;
    }
    return NaN;
}
