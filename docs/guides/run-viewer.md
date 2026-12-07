# Run viewer

The run viewer is a W&B-style page for runs that keep their log in their
output folder (`log.jsonl`, `storage.enabled: true`, foil_control's default).
Unlike W&B, the whole run is one run, not one per episode. There is no sync
and no internet: a small server reads the logs and the page draws its own
charts.

## Run it

From the FlowGames checkout:

```bash
uv run flowgames-run-viewer --results results/experiments
```

`uv run --no-sync python -m flowgames.run_viewer` takes the same options.
It prints the links to open. By default it listens on this machine only
(<http://127.0.0.1:8790>). On a remote machine, start it there (in tmux, so
it keeps running), then either:

- listen on the machine's Tailscale address and open the printed link from
  your laptop:

  ```bash
  uv run flowgames-run-viewer --results results/experiments --host 100.93.224.45
  ```

  `--host 0.0.0.0` listens on every address, including the local network.
- or keep the default and tunnel the port from your laptop:

  ```bash
  ssh -N -L 8790:localhost:8790 <machine>
  ```

Options: `--port` (default 8790), `--host`, `--results` (any folder holding
`<experiment>/<run>/log.jsonl`, up to two folders deep, such as a baseline
run's steps) and `--cache` (default `~/.cache/flowgames/run_viewer`).

## What it shows

Every metric the run logged gets a chart, in sections:

| Section | What | For example |
|---|---|---|
| Agent | `agent0/`, on episode time, and the score per episode | reward, actions, observations |
| Trials | the search's `artifacts/*.json`, a sortable table | each trial's scores and controls, the best highlighted |
| Camera | `images/` and `videos/`, one file per episode | the image or video of the chosen episode |
| Per episode | metrics logged once per episode | the neutral reference forces, memory, cumulative reward |
| Per trial | metrics a search logs once per trial | scores, controls, acquisition values |
| Load cell, Measurements, Foil, Propellers | each namespace logged on episode time | forces, joint angles, commanded and measured positions, propeller speeds |
| Timings | `timing/` on episode time, in ms, and a table of the once-per-run and once-per-episode durations | the agent's cycle, the devices' loops |
| Warnings and errors | log messages of level warning and above, counted by message | a propeller resent its speed command |
| Transport | the transport counters, folded by default | queue depths, dropped messages |

A namespace the viewer does not know gets its own section, named after it.

## Using it

- **View: Whole run.** The episodes are laid end to end on the run's time,
  with a dashed line between episodes.
- **View: Episodes.** Each episode is on its own time, with either the mean
  ± 1σ across the selected episodes or one line per episode, faint for early
  episodes and strong for late ones.
- **Average over: off, 1 s, 10 s or episode.** Off draws one point per pixel
  with a min–max band; the others draw the window's mean with an optional
  ±1σ band. Episode averages each episode over its own samples.
- **Episodes:** choose a range (1-based), or *all*, *first 10* or *last 10*.
- **Zoom.** Drag across a chart to zoom every chart in; double-click to zoom
  out. Clicking an episode's label or its score zooms into that episode and
  shows its camera file.
- **Camera:** step through episodes, type one, or click a thumbnail; videos
  can be scrubbed.
- **Trials:** click a column to sort by it.
- **Legend:** click a line to hide or show it.
- **Filter charts:** type to keep only the charts, trials or messages that
  match.
- **Sections** fold when you click their title.
- **Saved and live:** the page remembers its view, averaging and folded
  sections in this browser. A run whose log changed in the last minute
  refreshes every 10 s.

A URL can open a view directly:
`?run=foil_control/<run>&view=episodes&avg=1&lines=each&first=41&last=50`
(also `band=0`, and `x0`/`x1` in seconds for a zoom).

## How it reads logs

- **Reading:** each log is read in the background, once and incrementally (a
  growing log continues where it stopped). A 3 GB log (50 episodes of 60 s)
  takes about a minute the first time.
- **Cache:** what was read is cached under `--cache`, keyed by the log's
  path. Delete the folder to start over.
- **Drawing:** charts get one point per pixel, computed on the server, so
  each view is a few hundred kB.
- **Files:** only a run's `images/`, `videos/` and `artifacts/` folders are
  served, with byte ranges so videos can be scrubbed.
