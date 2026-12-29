# Episode recording

The recording component saves episode snapshots or video clips from a network
stream. It has its own launcher and configuration, independent of the PIV
camera's triggering, image-pair publication, calibration, and flow estimation.
Both components use the existing component lifecycle and artifact storage.

## Foil-control setup

Enable snapshots or video with the existing experiment settings:

```bash
uv run python -m experiments.foil_control.setup_v1.run agent=static \
  network_camera.mode=image network_camera.capture_at_s=30

uv run python -m experiments.foil_control.setup_v1.run agent=static \
  network_camera.mode=video
```

PIV observations can run alongside recording, for example with
`agent=dreamer agent.observations=[joint_angles,forces,flow] network_camera.mode=video`.
`vision` controls the PIV camera; `network_camera` controls the recorder.
Zeroing the flow observation removes the PIV process while recording continues,
unless `vision.log_full_s.image` keeps the camera to log its images.

`network_camera.mode=none` disables recording. Override stream settings with
`+network_camera.camera_config.url=srt://camera:8500` or the shared
`camera_network` entry in `local.yaml`. `frame_rate`, `image_width`, and
`image_height` set snapshot cadence and dimensions. Video preserves the
source codec, frame rate, and resolution; it does not decode preview images.
Hardware snapshots require FFmpeg. Video also requires FFprobe.

Images are stored as `images/network_camera/<episode>.jpg` when local storage
is enabled. Video clips are stored as `videos/network_camera/<episode>.mp4`
in the run folder. Episode numbers use four digits, starting at `0000`.

## Timing and availability

Image mode continuously acquires frames and saves the first one received at
or after `capture_at_s` in each active episode. This is a reception deadline,
not an exposure timestamp: stream latency and buffering can delay the image.
An episode that ends before an eligible frame arrives produces a warning.
Frames received between episodes are discarded.

Video mode keeps one stream connection open across episodes and copies its
encoded packets to temporary Matroska files. Episode commands mark clip
boundaries on the wall clock. Stream-copy extraction follows keyframes, so
clips can begin early or end short. A reconnect creates another source file;
a clip spanning that reconnect currently contains only its first segment and
logs a warning. The input codec must be compatible with MP4 for extraction.

Startup waits up to `first_frame_timeout_s` (default 60) for decoded image
input or recorded video progress. Recording is optional by default: an
unavailable source warns and lets the experiment continue while acquisition
retries. A recording node configured with `required=true` fails startup when
that deadline expires and reports a fatal error if its worker terminates.

`timeout_s` bounds a frame read or stalled video progress; choose a value
longer than the stream's keyframe interval. `reconnect_s` delays reconnects.
`skip_s` discards the initial decoded frames after an image-mode connection.
`clip_flush_s` lets the recording flush before background extraction, and
`clip_timeout_s` bounds each FFmpeg or FFprobe invocation.

Shutdown finishes pending clips. Successful exports appear at the final MP4
path only after extraction completes. Video packet timestamps must overlap
the episode; an export containing only older footage is treated as a failure.
Failed exports remove incomplete MP4 files and retain `recording_*.mkv`
sources in the video directory for recovery.

## Simulation

With `FLOWGAMES_SIM=true`, image mode produces deterministic synthetic frames
without FFmpeg. Video mode generates a local 10 FPS test pattern through FFmpeg and
uses the same episode extraction and cleanup behavior as hardware recording.
It requires FFmpeg with the `libx264` encoder and FFprobe. Neither mode runs
PIV processing or a flow simulation.
