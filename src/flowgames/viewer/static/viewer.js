// FlowGames viewer -- per-stream "live / waiting" badges (images) and
// sliding-window line plots (numeric panels: torque, commanded vs. feedback).
// Shared plotting helpers (niceStep / drawPlot / lastVal) come from plot.js,
// loaded before this file.
(function () {
    "use strict";

    const layout = window.VIEWER_LAYOUT || {
        streams: [],
        panels: [],
        poll_hz: 4,
    };
    const WINDOW_S = layout.window_seconds || 20;
    const clock = document.getElementById("clock");

    function setStatus(name, ready) {
        const el = document.querySelector('[data-status="' + name + '"]');
        if (!el) return;
        el.textContent = ready ? "live" : "waiting";
        el.classList.toggle("ok", ready);
        el.classList.toggle("warn", !ready);
    }

    // Measured publish rate badge (auto-hides while empty via .hz:empty CSS).
    function fmtHz(hz) {
        return hz && hz > 0 ? hz.toFixed(1) + " Hz" : "";
    }
    function setHz(key, hz) {
        const el = document.querySelector('[data-hz="' + key + '"]');
        if (el) el.textContent = fmtHz(hz);
    }

    // Rolling per-series buffers: /api/state?since=<t> returns only samples
    // newer than the previous poll's `now`, so each poll transfers a small
    // delta and the client owns the window.
    const seriesBuf = {};
    let lastNow = null;
    const PRUNE_MARGIN_S = 2;

    function mergeSeries(data, replace) {
        const incoming = data.series || {};
        if (replace) {
            for (const key in seriesBuf) delete seriesBuf[key];
        }
        for (const key in incoming) {
            const buf = seriesBuf[key] || (seriesBuf[key] = []);
            buf.push(...incoming[key]);
        }
        const horizon = (data.now || 0) - WINDOW_S - PRUNE_MARGIN_S;
        for (const key in seriesBuf) {
            const buf = seriesBuf[key];
            let drop = 0;
            while (drop < buf.length && buf[drop][0] < horizon) drop++;
            if (drop > 0) buf.splice(0, drop);
        }
    }

    function renderPanels(state) {
        const now = state.now || 0;
        const hzMap = state.hz || {};
        (layout.panels || []).forEach((p) => {
            const card = document.querySelector(`[data-panel="${p.name}"]`);
            if (!card) return;
            // Panel rate = the fastest contributing series (they usually share a
            // topic cadence); shows how fast this group is actually publishing.
            const panelHz = Math.max(
                0,
                ...p.series.map((s) => hzMap[s.key] || 0),
            );
            setHz("panel:" + p.name, panelHz);
            setStatus("panel:" + p.name, panelHz > 0);
            const lines = p.series.map((s) => ({
                color: s.color,
                pts: seriesBuf[s.key] || [],
            }));
            drawPlot(card.querySelector(".num-plot"), lines, now, WINDOW_S);
            p.series.forEach((s) => {
                const el = card.querySelector(`[data-readout="${s.key}"] b`);
                if (!el) return;
                const last = lastVal(seriesBuf[s.key] || []);
                el.textContent = Number.isNaN(last) ? "--" : last.toFixed(3);
            });
        });
    }

    async function pollStatus() {
        try {
            const data = await (
                await fetch("/api/status", { cache: "no-store" })
            ).json();
            if (clock && data.now) clock.textContent = data.now;
            const streams = data.streams || {};
            for (const name in streams) {
                // One liveness rule everywhere: data flowing now (same as
                // the numeric panels), not "a frame arrived once".
                setStatus(name, (streams[name].hz || 0) > 0);
                setHz(name, streams[name].hz);
            }
        } catch (e) {
            /* transient fetch errors are ignored; next tick retries */
        }
    }

    async function pollState() {
        if (!(layout.panels || []).length) return;
        try {
            const url =
                lastNow === null ? "/api/state" : "/api/state?since=" + lastNow;
            const data = await (await fetch(url, { cache: "no-store" })).json();
            // A backend restart rewinds its clock: this response is empty
            // (since is in its future), so drop the stale buffers and let
            // the next poll refetch the full window.
            const restarted = lastNow !== null && (data.now || 0) < lastNow;
            mergeSeries(data, lastNow === null || restarted);
            lastNow = restarted ? null : data.now || 0;
            renderPanels(data);
        } catch (e) {
            /* transient: keep polling */
        }
    }

    const periodMs = 1000 / (layout.poll_hz || 4);
    pollStatus();
    pollState();
    setInterval(pollStatus, periodMs);
    setInterval(pollState, periodMs);
})();
