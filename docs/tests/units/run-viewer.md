# Run viewer tests

`tests/units/run_viewer/` covers the run viewer, which serves a run's logs,
camera files and search trials as one page. The fixtures write small run
folders in the format the experiments write them.

| File | What it tests |
|---|---|
| `test_run_viewer_logs.py` | Reading `log.jsonl`: every metric logged in an episode is kept on the episode's time, not only four namespaces; metrics logged outside episodes become step series by origin (summary, search trials, transport); warnings and errors are counted by message, with decimals merged and a motor's ID kept; indexed keys, transport channels and memory processes share a chart; a growing log is read where it stopped; the cache is resumed only when it matches the log; a replaced log is read again; the sections listed for a run. |
| `test_run_viewer_views.py` | Chart data: per-bin statistics and gaps, bin edges for each averaging, the zoom, five-digit rounding; propeller and foil series on the run's time, the per-episode average over each episode's own samples, the episodes view, the episode range; per-episode, per-trial and per-sample charts numbered from 1, with long series binned. |
| `test_run_viewer_server.py` | The HTTP server: the page, nested run folders, the sections a run's data makes and their order, the view, messages, media listing by episode, files whole and by byte range (refusing anything outside the media and artifacts folders), trials in trial order, 404s, `Range` parsing, the run's settings, the listen addresses and links, and the command line. |
