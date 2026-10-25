# Simulation and hardware configs

One config describes a component for both backends. The hardware fields are
first-class -- the config states what the device is -- and a `sim_config`
adjunct carries what only the simulated backend needs (a synthetic scene, a
generated signal). The two sit side by side in the same file; each backend
reads its part and ignores the other's.

## Backend selection happens once, in the component

`FLOWGAMES_SIM` (via `flowgames.settings.RUN_ON_HARDWARE`) is consulted by
the component's own factory or launcher in `src/flowgames`, at load time, to
pick which backend consumes the config. Examples of the pattern:

- `flowgames/torque/factory.py` picks the GSV-3 sensor or the simulated one;
  `TorqueSensorConfig` carries the serial fields and `sim_config` together.
- `flowgames/vision/camera.py` picks the camera class, and parses the config
  as the class the selected backend consumes, so hardware-only fields (the
  laser) are neither validated nor warned about in simulation.
- `flowgames/sim_water_channel/__init__.py` swaps in a no-op launcher on
  hardware, so a declared channel is simply inert there.

Validation follows the same split: a value only one backend consumes is
checked by that backend at load, never earlier.

## Experiments compose configs and never branch

Code under `src/experiments` loads the shared component files, edits values,
and hands each config to its component. It must not reference
`RUN_ON_HARDWARE`; `tests/repo/test_backend_branch_guard.py` fails on any new
reference. If an experiment seems to need a branch, the difference belongs in
the config (both variants side by side) or in the component (a load-time
decision), not in the experiment.

## Overrides are config edits

A run-level knob edits existing config values before the configs reach the
components. An override that stands for one meaning may write several keys --
`topic_hz` sets every rate because it means one rate everywhere -- but a knob
must not bundle values with different meanings; expose the real keys instead.
Derived values follow the same ownership rule: what a component can default
from its own inputs (a published shape from the selected camera, a flow grid
from the estimator's resize) is the component's to derive, not the caller's
to precompute.

## Machine identity lives in local.yaml

The values identifying one tabletop water channel and the machine driving it
-- device serials and ports, calibration results, vendor install paths --
are not configuration either backend owns: they belong to the install.
They live in the git-ignored `local.yaml` at the repository root
(`flowgames.local_config`), with `local.yaml.example` as the template a new
install copies; committed configs keep `null` sentinels in their place. Each
overlay section is named after a config file's stem and deep-merges over
that config wherever it is loaded -- the shared experiment configs, the
diagnostics, and the dashboard all layer it. See
`docs/hw_diagnostics/local-config.md` for the fresh-install walkthrough.

## No absolute filesystem paths in committed configs

A committed config never names a path that exists on one machine only (a
home directory, a training workspace). Two cases cover what it needs:

- **Model weights** are W&B model artifacts, referenced by a
  `wandb://entity/project/name:version[/subpath]` URI in the estimator's
  `load_from`; FlowGym downloads them on first use. Pin an explicit
  version, not `latest`, so a run is reproducible. The weights move to
  Hugging Face once the project is open-sourced.
- **Machine-specific paths** (vendor libraries, device nodes) are
  `local.yaml` values, with a `null` sentinel in the committed config as
  above.

Comments in a config say what a file is and how to use it, not figures that
change with the checkpoint (seeds, steps, scores, crop coordinates); those
belong in the artifact's metadata.
