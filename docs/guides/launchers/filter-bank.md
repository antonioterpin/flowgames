# Filter bank launcher

## Tutorial: how to configure publishing

This launcher runs a FilterBankPublisher that:
- receives raw values on its input topic,
- applies a stateful filter function on every incoming sample,
- publishes filtered values either at a fixed rate or event-driven.

### Important behavior

- The filter is advanced for each incoming sample in `on_input`.
- If `sampling_hz > 0`, publishing is timer-based at that rate.
- Timer mode performs at most one publish after a late wake. Missed slots are
  dropped and the next deadline is one period after recovery, so stale filter
  output is not replayed in a burst.
- If `sampling_hz` is omitted or `0`, publishing happens immediately inside `on_input` (no timer-based sampling).
- On `start_episode`, the node calls `filter_fn(None)` to bootstrap an initial value and publishes it at episode start.
- Filter reset is explicit: the environment must send `FlowGamesCmd(command="reset_filter_bank")` on the node command topic.

Set the reset command's `data={"warmup_samples": 30}` to wait for 30 fresh,
successfully processed, non-`None` inputs before the node reports ready.
The default is zero, which reports ready immediately. To retain this
history at episode start, the filter should return its current estimate
when called with `None`.

### Config keys

#### Required
- `name` (str): TinyROS node name.
- `info_topic` (str): Topic used for lifecycle/status messages (ready / fatal / terminated).
- `output_topic` (str): Topic where filtered values are published.
- `first_episode_number` (int): Initial episode number used by ComponentNode lifecycle handling.

#### Optional
- `sampling_hz` (float | int): Publish rate in Hz. Use `sampling_hz > 0` for timer-based publishing. If omitted or `0`, publishing is event-driven in `on_input`.
- `publish` (bool): If True, publish filtered output values.
- `log` (bool): If True, log input values (event-based) and output values. Output logging follows sampling mode.

#### Runtime parameter
- `filter_fn_factory` (callable): Factory returning a callable stateful filter instance. The returned callable is invoked as `filter(value) -> filtered_value`. It must also handle `value=None` and return the initial bootstrap value for episode start.

### Example configuration

See the [configuration source](../../../src/experiments/shared/configs/filter_bank.yaml) for the current fields and settings.

### Event-driven example (no sampling)

See the [configuration source](../../../src/experiments/shared/filters.py) for the current fields and settings.

### Example factory

```python
def build_filter():
    alpha = 0.2
    y = None

    def ema(x):
        nonlocal y
        if x is None:
            return y
        y = x if y is None else alpha * x + (1.0 - alpha) * y
        return y

    return ema
```

## Source

[`src/flowgames/aux_nodes/filter_bank/filter_bank_launcher.py`](https://github.com/antonioterpin/flowgames/blob/main/src/flowgames/aux_nodes/filter_bank/filter_bank_launcher.py)
