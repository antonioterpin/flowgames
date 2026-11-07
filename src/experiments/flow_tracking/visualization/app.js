"use strict";
const $ = (id) => document.getElementById(id);
const PAPER_TIMES = [1, 10, 20, 29, 31, 33, 45, 59];
const state = {
    report: null,
    epoch: 0,
    controller: null,
    observer: null,
    queue: [],
    active: 0,
    urls: [],
    cache: new Map(),
};
const fixed = (value, n = 2) =>
    Number.isFinite(value) ? value.toFixed(n) : "—";
function element(tag, cls, text) {
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined) node.textContent = text;
    return node;
}
function notice(id, text) {
    $(id).textContent = text;
    $(id).hidden = !text;
}
async function api(path) {
    const response = await fetch(path, {
        cache: "no-store",
        signal: state.controller.signal,
    });
    if (!response.ok) {
        let data;
        try {
            data = await response.json();
        } catch {
            data = {};
        }
        throw new Error(data.error || `Request failed (${response.status})`);
    }
    return response;
}
function enqueue(job) {
    state.queue.push(job);
    pump();
}
function pump() {
    while (state.active < 2 && state.queue.length) {
        const job = state.queue.shift();
        state.active++;
        Promise.resolve()
            .then(job)
            .finally(() => {
                state.active--;
                pump();
            });
    }
}
function timestamp(record) {
    if (!record) return "No match at this time";
    return `${fixed(record.time, 3)} s · Δ ${record.offset >= 0 ? "+" : ""}${fixed(record.offset, 3)} s`;
}
async function frameData(record, channel, flow, preprocessed) {
    const view = preprocessed ? "preprocessed" : "raw";
    const key = `${state.report.generation}/${record.id}/${flow ? "flow" : channel}/${view}`;
    if (state.cache.has(key)) return state.cache.get(key);
    const promise = (async () => {
        const response = await api(
            `/api/frames/${record.id}?generation=${state.report.generation}&channel=${channel}&view=${view}`,
        );
        if (flow) return response.json();
        const url = URL.createObjectURL(await response.blob());
        state.urls.push(url);
        return url;
    })();
    state.cache.set(key, promise);
    try {
        return await promise;
    } catch (error) {
        state.cache.delete(key);
        throw error;
    }
}
function drawFlow(canvas, data) {
    const width = 320,
        height = Math.round(width / state.report.flow_aspect);
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext("2d"),
        [rows, cols] = data.shape,
        vectors = data.vectors;
    const cw = width / cols,
        ch = height / rows,
        palette = state.report.palette;
    for (let y = 0; y < rows; y++)
        for (let x = 0; x < cols; x++) {
            const [u, v] = vectors[y][x],
                index = Math.min(255, Math.round((Math.hypot(u, v) / 6) * 255));
            ctx.fillStyle = `rgb(${palette[index].join(",")})`;
            ctx.fillRect(x * cw, (rows - 1 - y) * ch, cw + 0.5, ch + 0.5);
        }
    ctx.strokeStyle = ctx.fillStyle = "#fff";
    ctx.lineWidth = width * 0.0035;
    // Paper convention: sample [1::2, 1::2], reflect rows, reverse v once,
    // and retain a fixed 0.64 grid-unit length per displacement pixel.
    const arrowScale = (0.64 * width) / cols;
    for (let y = 1; y < rows; y += 2)
        for (let x = 1; x < cols; x += 2) {
            const [u, v] = vectors[rows - 1 - y][x];
            const cx = (x + 0.5) * cw,
                cy = (y + 0.5) * ch,
                dx = u * arrowScale,
                dy = -v * arrowScale;
            const length = Math.hypot(dx, dy);
            if (length < 1e-7) {
                ctx.beginPath();
                ctx.arc(cx, cy, 0.8, 0, Math.PI * 2);
                ctx.fill();
                continue;
            }
            const ex = cx + dx / 2,
                ey = cy + dy / 2,
                angle = Math.atan2(dy, dx),
                tip = Math.min(width * 0.014, length * 0.4);
            ctx.beginPath();
            ctx.moveTo(cx - dx / 2, cy - dy / 2);
            ctx.lineTo(ex, ey);
            ctx.moveTo(
                ex - tip * Math.cos(angle - 0.42),
                ey - tip * Math.sin(angle - 0.42),
            );
            ctx.lineTo(ex, ey);
            ctx.lineTo(
                ex - tip * Math.cos(angle + 0.42),
                ey - tip * Math.sin(angle + 0.42),
            );
            ctx.stroke();
        }
    ctx.lineWidth = 0.8;
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(0, height / 2);
    ctx.lineTo(width, height / 2);
    ctx.stroke();
    ctx.setLineDash([]);
}
function mediaBlock(record, channel, flow, preprocessed = false) {
    const block = element("div", "media-block"),
        label = element(
            "div",
            "tile-label",
            flow
                ? "Flow magnitude"
                : `${preprocessed ? "Preprocessed" : "Raw"} ${channel ? "B" : "A"}`,
        );
    const stage = element("div", flow ? "flow-stage" : "image-stage");
    if (!flow && !preprocessed) stage.classList.add("raw-image");
    const display = element(flow ? "canvas" : "img"),
        message = element("p", "", record ? "Loading…" : "No saved match");
    if (flow)
        display.setAttribute(
            "aria-label",
            "Flow magnitude and scaled velocity arrows",
        );
    else {
        display.alt = `${preprocessed ? "Preprocessed" : "Raw"} PIV exposure ${channel ? "B" : "A"}`;
        display.hidden = true;
    }
    stage.append(display, message);
    block.append(label, stage, element("div", "stamp", timestamp(record)));
    const epoch = state.epoch;
    const load = () => {
        if (!record) return;
        enqueue(async () => {
            if (epoch !== state.epoch || !block.isConnected) return;
            try {
                const data = await frameData(
                    record,
                    channel,
                    flow,
                    preprocessed,
                );
                if (epoch !== state.epoch || !block.isConnected) return;
                if (flow) drawFlow(display, data);
                else {
                    display.src = data;
                    display.hidden = false;
                }
                message.hidden = true;
                block.dataset.loaded = "true";
            } catch (error) {
                if (
                    error.name !== "AbortError" &&
                    epoch === state.epoch &&
                    block.isConnected
                )
                    message.textContent = error.message;
            }
        });
    };
    return { block, load };
}
function showDetail(episode, snapshot) {
    $("detail-title").textContent =
        `Episode ${episode.number + 1} · requested ${snapshot.requested} s`;
    $("detail-subtitle").textContent =
        `Log episode ${episode.number} · common magnitude scale 0–6 px/pair · vertically reflected view`;
    const nodes = [
        mediaBlock(snapshot.flow, 0, true),
        mediaBlock(snapshot.image_a, 0, false),
        mediaBlock(snapshot.image_b, 1, false),
        mediaBlock(snapshot.image_a, 0, false, true),
        mediaBlock(snapshot.image_b, 1, false, true),
    ];
    $("detail-media").replaceChildren(...nodes.map((n) => n.block));
    $("detail").showModal();
    nodes.forEach((n) => n.load());
}
function drawChart(canvas, episode, bounds) {
    const width = 310,
        height = 180,
        dpr = window.devicePixelRatio || 1;
    canvas.width = width * dpr;
    canvas.height = height * dpr;
    const ctx = canvas.getContext("2d");
    ctx.scale(dpr, dpr);
    ctx.font = "9px system-ui";
    const left = 35,
        right = width - 10,
        top = 14,
        bottom = height - 23;
    const x = (t) => left + (t / bounds.duration) * (right - left),
        y = (v) =>
            bottom -
            ((v - bounds.min) / (bounds.max - bounds.min)) * (bottom - top);
    for (let i = 0; i <= 4; i++) {
        const value = bounds.min + ((bounds.max - bounds.min) * i) / 4,
            py = y(value);
        ctx.strokeStyle = "#e9edf3";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(left, py);
        ctx.lineTo(right, py);
        ctx.stroke();
        ctx.fillStyle = "#8895a7";
        ctx.textAlign = "right";
        ctx.fillText(fixed(value, 1), left - 7, py + 3);
    }
    for (let i = 0; i <= 4; i++) {
        const t = (bounds.duration * i) / 4;
        ctx.textAlign = "center";
        ctx.fillText(fixed(t, 0), x(t), bottom + 16);
    }
    ctx.strokeStyle = "#dae2ec";
    ctx.setLineDash([2, 4]);
    for (const t of state.report.times) {
        ctx.beginPath();
        ctx.moveTo(x(t), top);
        ctx.lineTo(x(t), bottom);
        ctx.stroke();
    }
    ctx.save();
    ctx.beginPath();
    ctx.rect(left, top, right - left, bottom - top);
    ctx.clip();
    for (const [column, color, dashed] of [
        [1, "#3974d6", false],
        [2, "#128578", false],
        [3, "#3974d6", true],
        [4, "#128578", true],
    ]) {
        ctx.strokeStyle = color;
        ctx.lineWidth = dashed ? 1.2 : 1.4;
        ctx.setLineDash(dashed ? [5, 3] : []);
        ctx.globalAlpha = dashed ? 0.7 : 1;
        ctx.beginPath();
        episode.series.forEach((row, i, all) => {
            if (!i || row[0] - all[i - 1][0] > 1)
                ctx.moveTo(x(row[0]), y(row[column]));
            else {
                if (dashed) ctx.lineTo(x(row[0]), y(all[i - 1][column]));
                ctx.lineTo(x(row[0]), y(row[column]));
            }
        });
        ctx.stroke();
    }
    ctx.restore();
    ctx.setLineDash([]);
    ctx.globalAlpha = 1;
}
function renderReport() {
    const report = state.report;
    $("run-name").textContent = report.run;
    $("snapshot-time").textContent =
        `Loaded ${new Date(report.captured_at * 1000).toLocaleString()}`;
    $("episode-count").textContent = report.episodes.length.toLocaleString();
    $("sample-count").textContent = report.episodes
        .reduce((sum, ep) => sum + ep.samples, 0)
        .toLocaleString();
    $("selection-count").textContent = `${report.times.length} common times`;
    let missing = 0,
        total = 0,
        overwritten = 0;
    for (const ep of report.episodes) {
        overwritten += ep.overwritten;
        for (const s of ep.snapshots) {
            total++;
            if (!s.image_a || !s.image_b) missing++;
        }
    }
    notice(
        "availability",
        missing
            ? `${missing} of ${total} selected times have no complete surviving PIV pair within ±${report.tolerance} s.${overwritten ? ` ${overwritten.toLocaleString()} image records were overwritten by reused filenames.` : ""} Missing images are shown explicitly; flow snapshots are selected independently.`
            : "",
    );
    const ctx = $("colorbar").getContext("2d");
    for (let x = 0; x < 100; x++) {
        ctx.fillStyle = `rgb(${report.palette[Math.round((x / 99) * 255)].join(",")})`;
        ctx.fillRect(x, 0, 1, 9);
    }
    $("columns").replaceChildren(
        ...[
            "label-col",
            "plot-col",
            ...report.times.map(() => "snapshot-col"),
        ].map((cls) => element("col", cls)),
    );
    const header = element("tr");
    header.append(element("th", "", "Episode"));
    const plotHead = element("th", "", "Mean horizontal flow");
    plotHead.append(
        element("small", "", "Upper / lower + reference · px/pair"),
    );
    header.append(plotHead);
    report.times.forEach((t) => {
        const th = element("th", "", `${t} s`);
        th.append(element("small", "", "Flow + PIV pair"));
        header.append(th);
    });
    $("table-head").replaceChildren(header);
    $("rows").replaceChildren();
    const bounds = {
        min: -2.2,
        max: 0.2,
        duration: Math.max(
            1,
            ...report.times,
            ...report.episodes.map((e) => e.duration),
        ),
    };
    for (const ep of report.episodes)
        for (const row of ep.series)
            for (const value of row.slice(1)) {
                bounds.min = Math.min(bounds.min, value);
                bounds.max = Math.max(bounds.max, value);
            }
    const pad = (bounds.max - bounds.min) * 0.08;
    bounds.min -= pad;
    bounds.max += pad;
    state.observer = new IntersectionObserver(
        (entries) => {
            for (const entry of entries)
                if (entry.isIntersecting) {
                    state.observer.unobserve(entry.target);
                    entry.target.loadMedia();
                }
        },
        { root: $("report-scroll"), rootMargin: "180px", threshold: 0 },
    );
    for (const episode of report.episodes) {
        const row = element("tr");
        row.dataset.episode = String(episode.number);
        const label = element("th");
        label.scope = "row";
        label.append(
            element("span", "episode-dot"),
            element(
                "strong",
                "",
                `Episode ${String(episode.number + 1).padStart(2, "0")}`,
            ),
            element(
                "small",
                "",
                `log ${episode.number} · ${fixed(episode.duration, 1)} s`,
            ),
            element("small", "", `${episode.samples.toLocaleString()} samples`),
        );
        const plot = element("td", "plot-cell"),
            canvas = element("canvas", "tracking-chart");
        canvas.setAttribute(
            "aria-label",
            `Episode ${episode.number + 1}: upper and lower mean horizontal flow against reference`,
        );
        const mae = element("div", "mae");
        mae.append(
            element("span", "upper", `Upper MAE ${fixed(episode.top_mae)}`),
            element("span", "lower", `Lower MAE ${fixed(episode.bottom_mae)}`),
        );
        plot.append(
            canvas,
            element("div", "chart-caption", "Episode time (s)"),
            mae,
        );
        row.append(label, plot);
        for (const snapshot of episode.snapshots) {
            const cell = element("td"),
                tile = element("div", "snapshot");
            tile.tabIndex = 0;
            tile.setAttribute("role", "button");
            tile.setAttribute(
                "aria-label",
                `Inspect episode ${episode.number + 1} at ${snapshot.requested} seconds`,
            );
            const flow = mediaBlock(snapshot.flow, 0, true),
                imageA = mediaBlock(snapshot.image_a, 0, false),
                imageB = mediaBlock(snapshot.image_b, 1, false),
                processedA = mediaBlock(snapshot.image_a, 0, false, true),
                processedB = mediaBlock(snapshot.image_b, 1, false, true);
            const pair = element("div", "pair");
            pair.append(imageA.block, imageB.block);
            const processedPair = element("div", "pair");
            processedPair.append(processedA.block, processedB.block);
            tile.append(flow.block, pair, processedPair);
            tile.loadMedia = () => {
                flow.load();
                imageA.load();
                imageB.load();
                processedA.load();
                processedB.load();
            };
            tile.addEventListener("click", () => showDetail(episode, snapshot));
            tile.addEventListener("keydown", (e) => {
                if (e.key === "Enter" || e.key === " ") {
                    e.preventDefault();
                    showDetail(episode, snapshot);
                }
            });
            cell.append(tile);
            row.append(cell);
            state.observer.observe(tile);
        }
        $("rows").append(row);
        drawChart(canvas, episode, bounds);
    }
    $("empty").hidden = report.episodes.length > 0;
}
async function loadReport() {
    if ($("refresh").disabled) return;
    const values = $("times")
        .value.split(",")
        .map((t) => t.trim());
    const times = values.map(Number),
        tolerance = Number($("tolerance").value);
    if (
        values.some((v) => !v) ||
        times.length < 1 ||
        times.length > 12 ||
        times.some((t) => !Number.isFinite(t) || t < 0) ||
        new Set(times).size !== times.length ||
        !Number.isFinite(tolerance) ||
        tolerance <= 0 ||
        tolerance > 2
    ) {
        notice(
            "error",
            "Enter 1–12 distinct nonnegative times, separated by commas, and a tolerance greater than 0 and at most 2 seconds.",
        );
        return;
    }
    times.sort((a, b) => a - b);
    state.epoch++;
    state.controller?.abort();
    state.controller = new AbortController();
    state.observer?.disconnect();
    state.queue = [];
    state.urls.forEach(URL.revokeObjectURL);
    state.urls = [];
    state.cache.clear();
    $("detail").close();
    $("rows").replaceChildren();
    $("refresh").disabled = true;
    $("paper-times").disabled = true;
    $("midpoints").disabled = true;
    notice("error", "");
    notice(
        "loading",
        "Loading recorded episodes… The initial log scan may take a little longer. Later refreshes read only new records.",
    );
    const query = new URLSearchParams({
        times: times.join(","),
        tolerance: String(tolerance),
        gain: $("image-gain").value,
    });
    try {
        state.report = await (await api(`/api/report?${query}`)).json();
        history.replaceState(null, "", `?${query}`);
        $("times").value = times.join(", ");
        renderReport();
    } catch (error) {
        if (error.name !== "AbortError")
            notice("error", `Could not load the report: ${error.message}`);
    } finally {
        notice("loading", "");
        $("refresh").disabled = false;
        $("paper-times").disabled = false;
        $("midpoints").disabled = false;
    }
}
$("controls").addEventListener("submit", (event) => {
    event.preventDefault();
    loadReport();
});
$("paper-times").addEventListener("click", () => {
    $("times").value = PAPER_TIMES.join(", ");
    loadReport();
});
$("midpoints").addEventListener("click", () => {
    $("times").value = "15, 45";
    loadReport();
});
$("close-detail").addEventListener("click", () => $("detail").close());
$("image-gain").addEventListener("change", () => {
    document.body.dataset.pivGain = $("image-gain").value;
    const query = new URLSearchParams(location.search);
    query.set("gain", $("image-gain").value);
    history.replaceState(null, "", `?${query}`);
});
$("detail").addEventListener("click", (event) => {
    if (event.target === $("detail")) {
        const r = $("detail").getBoundingClientRect();
        if (
            event.clientX < r.left ||
            event.clientX > r.right ||
            event.clientY < r.top ||
            event.clientY > r.bottom
        )
            $("detail").close();
    }
});
const params = new URLSearchParams(location.search);
if (params.has("times")) $("times").value = params.get("times");
if (params.has("tolerance")) $("tolerance").value = params.get("tolerance");
if (["1", "2", "4", "8", "16"].includes(params.get("gain")))
    $("image-gain").value = params.get("gain");
document.body.dataset.pivGain = $("image-gain").value;
loadReport();
