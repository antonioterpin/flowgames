"use strict";

const LAYOUT = window.DASHBOARD_LAYOUT || {};
const POLL_MS = 1000 / (LAYOUT.poll_hz || 10);
const WINDOW_S = LAYOUT.window_seconds || 20;
const C_CMD = "#2563eb"; // commanded / torque
const C_FB = "#d97706"; // feedback
const torqueHistory = {};
const motorHistory = {};
let stateCursor = null;
let stateHistoryId = null;
let statePollInFlight = false;
let statePollPending = false;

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
            }),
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

function isMissing(raw) {
    return typeof raw === "string" && raw.startsWith("missing");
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
        } else if (isMissing(raw)) {
            el.textContent = "not detected";
        } else {
            el.textContent = raw;
        }
    });
    applyVisibility(status);
}

// ---- dynamic visibility: what is not detected does not show up ----------
// A node whose setup failed reports "missing: <reason>". Its panel (or, for
// torque, its per-sensor card) is hidden and the node lands in the compact
// "not detected" strip, reason on hover. Nodes that error AFTER being online
// keep their panel (with a red badge): hardware that broke mid-run must stay
// visible, only hardware that was never there disappears.
function applyVisibility(status) {
    const gone = Object.entries(status).filter(([, raw]) => isMissing(raw));

    // Whole-panel nodes (each actuator, the camera).
    document.querySelectorAll("[data-node]").forEach((sec) => {
        sec.classList.toggle("hidden", isMissing(status[sec.dataset.node]));
    });

    // Torque: per-sensor cards, then the section once every card is gone.
    const cards = document.querySelectorAll(".plot-card[data-torque]");
    cards.forEach((card) => {
        card.classList.toggle("hidden", isMissing(status[card.dataset.torque]));
    });
    const torqueSec = document.querySelector('[data-panel="torque"]');
    if (torqueSec && cards.length) {
        torqueSec.classList.toggle(
            "hidden",
            [...cards].every((c) => c.classList.contains("hidden")),
        );
    }

    const strip = document.getElementById("undetected");
    if (!strip) return;
    strip.classList.toggle("hidden", !gone.length);
    strip.replaceChildren(
        Object.assign(document.createElement("span"), {
            className: "undetected-label",
            textContent: "not detected:",
        }),
        ...gone.map(([name, reason]) =>
            Object.assign(document.createElement("span"), {
                className: "undetected-chip",
                textContent: name,
                title: reason.replace(/^missing:\s*/, ""),
            }),
        ),
    );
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

// Sliding-window plotting helpers (niceStep / drawPlot / lastVal) are shared
// with the viewer and provided by plot.js, loaded before this file.

function renderTorque(torque, now) {
    document.querySelectorAll(".plot-card[data-torque]").forEach((card) => {
        const pts = torque[card.dataset.torque] || [];
        drawPlot(
            card.querySelector(".torque-plot"),
            [{ color: C_CMD, pts }],
            now,
            WINDOW_S,
        );
        const last = lastVal(pts, 1);
        card.querySelector(".plot-readout").innerHTML = `<b>${
            Number.isNaN(last) ? "—" : last.toFixed(4)
        }</b> N·m`;
    });
}

function renderMotors(motors, now) {
    document.querySelectorAll(".motor-card").forEach((card) => {
        const hist =
            motors[`${card.dataset.actuator}/${card.dataset.motor}`] || [];
        const showFb = card.dataset.feedback !== "0";
        const series = [{ color: C_CMD, pts: hist.map(([t, c]) => [t, c]) }];
        if (showFb) {
            series.push({ color: C_FB, pts: hist.map(([t, , f]) => [t, f]) });
        }
        drawPlot(card.querySelector(".motor-plot"), series, now, WINDOW_S);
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

function mergeHistory(target, incoming, now, replace) {
    if (replace) {
        for (const key in target) delete target[key];
    }
    for (const key in incoming) {
        const history = target[key] || (target[key] = []);
        history.push(...incoming[key]);
    }
    const horizon = now - WINDOW_S;
    for (const key in target) {
        const history = target[key];
        let drop = 0;
        while (drop < history.length && history[drop][0] < horizon) drop++;
        if (drop > 0) history.splice(0, drop);
    }
}

async function poll() {
    if (statePollInFlight) {
        statePollPending = true;
        return;
    }
    statePollInFlight = true;
    try {
        const url =
            stateCursor === null
                ? "/api/state"
                : "/api/state?since=" + stateCursor;
        const data = await (await fetch(url)).json();
        const historyChanged =
            stateHistoryId !== null && data.history_id !== stateHistoryId;
        if (historyChanged) {
            mergeHistory(torqueHistory, {}, data.now || 0, true);
            mergeHistory(motorHistory, {}, data.now || 0, true);
            stateHistoryId = data.history_id;
            stateCursor = null;
            statePollPending = true;
            return;
        }
        mergeHistory(torqueHistory, data.torque || {}, data.now || 0, false);
        mergeHistory(motorHistory, data.motors || {}, data.now || 0, false);
        stateHistoryId = data.history_id;
        stateCursor = Number(data.cursor);
        applyStatus(data.status || {});
        applyRates(data.rates || {});
        renderTorque(torqueHistory, data.now || 0);
        renderMotors(motorHistory, data.now || 0);
        applyMotorMax(data.motor_max || {});
    } catch (e) {
        /* transient: keep polling */
    } finally {
        statePollInFlight = false;
        if (statePollPending) {
            statePollPending = false;
            setTimeout(poll, 0);
        }
    }
    document.getElementById("clock").textContent =
        new Date().toLocaleTimeString();
}

wireMotors();
wireStop();
poll();
setInterval(poll, POLL_MS);
