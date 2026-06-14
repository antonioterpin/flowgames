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

    function renderPanels(state) {
        const series = state.series || {};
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
            const lines = p.series.map((s) => ({
                color: s.color,
                pts: series[s.key] || [],
            }));
            drawPlot(card.querySelector(".num-plot"), lines, now, WINDOW_S);
            p.series.forEach((s) => {
                const el = card.querySelector(`[data-readout="${s.key}"] b`);
                if (!el) return;
                const last = lastVal(series[s.key] || []);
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
                setStatus(name, !!streams[name].ready);
                setHz(name, streams[name].hz);
            }
        } catch (e) {
            /* transient fetch errors are ignored; next tick retries */
        }
    }

    async function pollState() {
        if (!(layout.panels || []).length) return;
        try {
            renderPanels(
                await (await fetch("/api/state", { cache: "no-store" })).json(),
            );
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
