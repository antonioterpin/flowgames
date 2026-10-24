r"""Export recorded Goggles PIV pairs to one ZIP, without W&B or hardware.

Example (all settings must match the historical experiments):
    python scripts/export_viewer_dataset.py --output results/piv.zip \
        --run results/viewer_demo/20261021-203924 1 1 \
        --settings 20261021-203924 150 -150 150 150 \
        --run results/viewer_demo/20261021-204028 1 2 \
        --settings 20261021-204028 150 -150 150 150 \
        --pairs 20261021-203924 1-10,15 --time 20261021-204028 0 20

--pairs uses 1-based image1 occurrence indices in log.jsonl, including
incomplete pairs. --time uses image1's logged episode-relative seconds;
intervals are [start, end). Repeated selections are unioned per run, and
pair/time selections intersect. Only complete, unambiguous pairs are saved.
Use "auto" in place of a setting to read recorded metadata. The script reads
metadata.json/config.json inside each selected run and extra.config_wandb
objects in log.jsonl. --metadata RUN_NAME FILE adds a recorded JSON snapshot.
Supported JSON fields (motor IDs are string keys):
    {"propeller_speeds_rpm": {"8": 150, "20": -150},
     "cylinder_frequencies_hz": {"2": 1, "6": 1},
     "cylinder_amplitudes_rpm": {"2": 150, "6": 150}}
Recorded viewer motors-layout JSON fields are also supported. Missing values
must be supplied explicitly. Explicit CLI values override recorded values
with a warning on disagreement. Current YAML is never read. Propeller labels
use absolute RPM, shared when equal and ID-specific when unequal. Signed
speeds and parameter provenance remain in manifest.

controls.csv has one row per exported pair. The default layout retains its
cylinder/propeller<ID>_command_rpm columns; remapped layouts use
motor<ID>_command_rpm columns in numeric ID order. Commands come from logged
normalized actuator vectors and recorded RPM scales, not sine reconstruction.
Image/command times are episode-relative logging times: image1 logging time
selects the latest command log at or before it. Command logs occur after apply
and feedback, so this is NOT acquisition/exposure or exact application timing.
Missing/ambiguous evidence is flagged in status; unavailable RPMs stay empty.
Recorded configuration JSON may include motor_ids/max_actuation_speed and,
when debug ID mappings are absent, explicit command_motor_ids vector ordering.
"""

from __future__ import annotations

import argparse
import ast
import csv
import io
import json
import math
import os
import re
import sys
import tempfile
import zipfile
from bisect import bisect_right
from collections import Counter
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, cast

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def warn(message: str) -> None:
    """Report a skipped or ambiguous source record."""
    print(f"WARNING: {message}", file=sys.stderr)


def frequency(value: str, *, absolute: bool = False) -> str:
    """Validate a frequency and produce a filesystem-safe decimal label."""
    try:
        number = Decimal(str(value))
        if absolute:
            number = abs(number)
    except InvalidOperation as exc:
        raise ValueError(f"invalid numeric setting: {value}") from exc
    if not number.is_finite() or number < 0 or number > Decimal("1e6"):
        raise ValueError(
            f"setting must be finite and within 0..1000000: {value}"
        )
    if number == 0:
        return "0"
    label = format(number, "f")
    if len(label) > 80:
        raise ValueError(f"setting has excessive precision: {value}")
    return label.rstrip("0").rstrip(".") if "." in label else label


PARAMETERS = (
    "prop8_rpm",
    "prop20_rpm",
    "cyl2_hz",
    "cyl6_hz",
    "cyl2_amplitude_rpm",
    "cyl6_amplitude_rpm",
)


def recorded_settings(  # noqa: PLR0915 - legacy metadata formats
    root: Path, additional: list[Path]
) -> dict:
    """Read only run-local recorded metadata, never current configuration."""
    found = {key: {} for key in PARAMETERS}

    def collect(  # noqa: PLR0912 - legacy metadata formats
        config: dict, source: str
    ) -> None:
        if not isinstance(config, dict):
            return
        # W&B config JSON can wrap each top-level setting in {"value": ...}.
        config = {
            key: (
                value["value"]
                if isinstance(value, dict) and "value" in value
                else value
            )
            for key, value in config.items()
        }

        def add(key: str, value) -> None:
            if value is None:
                return
            # Preserve signed propeller settings; amplitudes are magnitudes.
            normalized = frequency(value, absolute=key.startswith("prop"))
            if key.startswith("prop") and Decimal(str(value)) < 0:
                normalized = "-" + normalized if normalized != "0" else "0"
            found[key].setdefault(normalized, set()).add(source)

        for key in PARAMETERS:
            add(key, config.get(key))
        for field, prefix, suffix, ids in (
            ("propeller_speeds_rpm", "prop", "_rpm", (8, 20)),
            ("cylinder_frequencies_hz", "cyl", "_hz", (2, 6)),
            ("cylinder_amplitudes_rpm", "cyl", "_amplitude_rpm", (2, 6)),
        ):
            values = config.get(field)
            if isinstance(values, dict):
                for motor_id in ids:
                    add(
                        f"{prefix}{motor_id}{suffix}", values.get(str(motor_id))
                    )
        # A JSON snapshot of the existing motors.yaml layout.
        for ids_key, values_key, prefix, suffix in (
            ("cylinder_ids", "cylinder_freqs_hz", "cyl", "_hz"),
            ("cylinder_ids", "cylinder_sine_rpms", "cyl", "_amplitude_rpm"),
            ("propeller_ids", "propeller_bias_rpms", "prop", "_rpm"),
        ):
            ids = config.get(ids_key)
            values = config.get(values_key)
            if isinstance(ids, list) and values is not None:
                if not isinstance(values, list):
                    values = [values] * len(ids)
                if len(ids) != len(values):
                    raise ValueError(
                        f"{source}: inconsistent {values_key} length"
                    )
                for motor_id, value in zip(ids, values):
                    key = f"{prefix}{motor_id}{suffix}"
                    if key in found:
                        add(key, value)
        ids = config.get("cylinder_ids", [])
        if isinstance(ids, list) and "cylinder_sine_rpms" not in config:
            for motor_id in ids:
                key = f"cyl{motor_id}_amplitude_rpm"
                if key in found:
                    add(key, config.get("cylinder_sine_rpm"))
        for key in ("motors", "config", "motor_config"):
            if isinstance(config.get(key), dict):
                collect(config[key], source)

    paths = [root / name for name in ("metadata.json", "config.json")]
    for path in [p for p in paths if p.is_file()] + additional:
        with path.open(encoding="utf-8") as handle:
            data = json.load(handle)
        if not isinstance(data, dict):
            raise ValueError(f"{path}: expected a JSON object")
        collect(data, str(path.resolve()))
    # The existing integration attaches W&B config to Goggles events.
    with (root / "log.jsonl").open(encoding="utf-8") as handle:
        seen = set()
        for line in handle:
            try:
                event = json.loads(line)
            except ValueError:
                continue  # read_pairs reports malformed records separately.
            if not isinstance(event, dict):
                continue
            config = event.get("extra.config_wandb")
            if isinstance(config, dict):
                identity = json.dumps(config, sort_keys=True)
                if identity not in seen:
                    collect(config, str(root / "log.jsonl"))
                    seen.add(identity)
    return found


def resolve_settings(
    root: Path, explicit: dict, metadata: list[Path]
) -> tuple[dict, dict]:
    """Resolve each historical setting and record its provenance."""
    recorded = recorded_settings(root, metadata)
    values, sources = {}, {}
    for key in PARAMETERS:
        value = explicit.get(key, "auto")
        candidates = recorded[key]
        if value != "auto":
            normalized = frequency(value, absolute=key.startswith("prop"))
            if key.startswith("prop") and Decimal(str(value)) < 0:
                normalized = "-" + normalized if normalized != "0" else "0"
            if candidates and set(candidates) != {normalized}:
                warn(
                    f"{root.name}: explicit {key}={normalized} "
                    f"overrides recorded {sorted(candidates)}"
                )
            values[key], sources[key] = normalized, ["explicit CLI argument"]
        elif len(candidates) == 1:
            values[key] = next(iter(candidates))
            sources[key] = sorted(candidates[values[key]])
        else:
            reason = "missing" if not candidates else "conflicting"
            raise ValueError(
                f"{root.name}: {reason} recorded {key}; "
                "supply frequencies via --run and RPM values via --settings"
            )
    return values, sources


def configuration_folder(settings: dict) -> str:
    """Build the canonical configuration label using propeller magnitudes."""
    prop8 = frequency(settings["prop8_rpm"], absolute=True)
    prop20 = frequency(settings["prop20_rpm"], absolute=True)
    propellers = (
        f"prop{prop8}RPM"
        if prop8 == prop20
        else f"prop8_{prop8}RPM_prop20_{prop20}RPM"
    )
    return (
        f"{propellers}_"
        f"cyl2_{settings['cyl2_hz']}Hz_{settings['cyl2_amplitude_rpm']}RPM_"
        f"cyl6_{settings['cyl6_hz']}Hz_{settings['cyl6_amplitude_rpm']}RPM"
    )


def indices(spec: str) -> set[int]:
    """Parse inclusive one-based ranges such as 1-10,15."""
    result = set()
    for part in spec.split(","):
        if not re.fullmatch(r"\d+(?:-\d+)?", part):
            raise ValueError(f"invalid pair selection: {spec}")
        limits = [int(value) for value in part.split("-")]
        first, last = limits[0], limits[-1]
        if first < 1 or last < first or last - first > 1_000_000:
            raise ValueError(f"invalid pair range: {part}")
        result.update(range(first, last + 1))
    return result


def read_pairs(  # noqa: PLR0912, PLR0915 - ordered pair validation
    root: Path,
) -> tuple[list[dict], int]:
    """Match consecutive image events by scope/step, never by filename."""
    events = []
    malformed = 0
    with (root / "log.jsonl").open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                event = json.loads(line)
                if not isinstance(event, dict):
                    raise ValueError("event is not an object")
            except ValueError:
                malformed += 1
                continue
            if event.get("kind") != "image" or event.get("extra.name") not in (
                "vision/image1",
                "vision/image2",
            ):
                continue
            event["_line"] = line_number
            events.append(event)
    if malformed:
        # An unreadable record could hide a duplicate or break the pairing.
        raise ValueError(
            f"{root}: {malformed} malformed JSONL records; "
            "repair the log before export"
        )
    by_key: dict[tuple[str, int], list[dict]] = {}
    paths = Counter(
        e.get("payload") for e in events if isinstance(e.get("payload"), str)
    )
    for event in events:
        scope, step = event.get("scope"), event.get("step")
        if isinstance(scope, str) and type(step) is int:
            by_key.setdefault((scope, step), []).append(event)
    pairs = []
    consumed = set()
    source_index = 0
    for first in events:
        if first["extra.name"] != "vision/image1":
            continue
        source_index += 1
        scope, step = first.get("scope"), first.get("step")
        context = (
            f"{root.name}: source pair {source_index} (line {first['_line']})"
        )
        if not isinstance(scope, str) or type(step) is not int:
            warn(f"{context}: missing scope/integer step; skipped")
            continue
        candidates = by_key.get((scope, step + 1), [])
        if len(by_key[(scope, step)]) != 1 or len(candidates) != 1:
            warn(f"{context}: missing or ambiguous consecutive image2; skipped")
            continue
        second = candidates[0]
        if (
            second["extra.name"] != "vision/image2"
            or second["_line"] <= first["_line"]
        ):
            warn(f"{context}: invalid image2 order/identity; skipped")
            continue
        files = []
        for event in (first, second):
            payload = event.get("payload")
            if not isinstance(payload, str) or paths[payload] != 1:
                warn(f"{context}: missing or reused image path; skipped")
                break
            relative = Path(payload)
            path = (root / relative).resolve()
            if (
                relative.is_absolute()
                or not path.is_relative_to(root)
                or path.suffix.lower() != ".png"
            ):
                warn(f"{context}: invalid PNG path {payload!r}; skipped")
                break
            try:
                with path.open("rb") as image:
                    if image.read(8) != PNG_SIGNATURE:
                        raise ValueError("not a PNG")
            except (OSError, ValueError) as exc:
                warn(f"{context}: unavailable PNG {payload!r}: {exc}; skipped")
                break
            files.append(path)
        if len(files) != 2:
            continue
        times = []
        for event in (first, second):
            custom = event.get("extra.custom_step")
            value = custom.get("time") if isinstance(custom, dict) else None
            times.append(
                float(value)
                if isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(value)
                else None
            )
        if (
            times[0] is not None
            and times[1] is not None
            and times[1] < times[0]
        ):
            warn(f"{context}: image2 timestamp precedes image1; skipped")
            continue
        pairs.append(
            {
                "source_index": source_index,
                "scope": scope,
                "steps": [step, step + 1],
                "times_s": times,
                "files": files,
                "source_paths": [first["payload"], second["payload"]],
            }
        )
        consumed.add(second["_line"])
    orphaned = sum(
        e["extra.name"] == "vision/image2" and e["_line"] not in consumed
        for e in events
    )
    if orphaned:
        warn(
            f"{root.name}: {orphaned} unmatched image2 records "
            "(including rejected pairs)"
        )
    if not source_index:
        warn(f"{root.name}: no recorded vision/image1 events")
    return pairs, source_index


COMMAND_RPM_FIELDS = (
    "cylinder2_command_rpm",
    "cylinder6_command_rpm",
    "propeller8_command_rpm",
    "propeller20_command_rpm",
)

CONTROLS_FIELDS = (
    "run_id",
    "pair_id",
    "image1_path",
    "image2_path",
    "image_pair_timestamp_s",
    "image2_logging_timestamp_s",
    "command_timestamp_s",
    "image_minus_command_s",
    *COMMAND_RPM_FIELDS,
    "command_scope",
    "command_step",
    "status",
    "timestamp_basis",
)


def read_controls(  # noqa: PLR0912, PLR0915 - command evidence parsing
    root: Path, metadata: list[Path], motor_config: dict | None = None
) -> dict:
    """Read command vectors and their recorded conversion/application evidence.

    Metrics flatten a vector into separate events sharing scope, step, and
    time. Its order is dict insertion order, not necessarily motor_ids order.
    The preceding successful ID-keyed command log verifies the vector mapping.
    Untimed/incomplete/failed batches must not silently fall back to older data.
    """
    scales = set()
    explicit_orders = set()

    def config_values(config) -> None:
        if not isinstance(config, dict):
            return
        config = {
            k: v["value"] if isinstance(v, dict) and "value" in v else v
            for k, v in config.items()
        }
        ids, limits = config.get("motor_ids"), config.get("max_actuation_speed")
        if isinstance(ids, (list, tuple)) and limits is not None:
            if type(limits) in (float, int):
                limits = [limits] * len(ids)
            if isinstance(limits, (list, tuple)) and len(ids) == len(limits):
                try:
                    mapping = tuple(
                        sorted(
                            (int(k), float(cast(Any, v)))
                            for k, v in zip(ids, limits)
                        )
                    )
                    if len(set(ids)) == len(ids) and all(
                        math.isfinite(v) and v > 0 for _, v in mapping
                    ):
                        scales.add(mapping)
                except (TypeError, ValueError):
                    pass
        # Only use an explicitly documented command order as a fallback.
        order = config.get("command_motor_ids")
        if isinstance(order, list) and all(type(k) is int for k in order):
            if len(set(order)) == len(order):
                explicit_orders.add(tuple(order))
        for key in ("config", "motors", "motor_config", "myactuator"):
            config_values(config.get(key))

    config_values(motor_config)
    for path in [root / n for n in ("metadata.json", "config.json")] + metadata:
        if path.is_file():
            config_values(json.loads(path.read_text()))
    groups, context, uncertain = {}, {}, set()
    with (root / "log.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            event = json.loads(line) if line.strip() else {}
            scope, payload = event.get("scope", ""), event.get("payload")
            config_values(event.get("extra.config_wandb"))
            if isinstance(payload, str):
                text = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", payload)
                if "Initialization completed for actuator: myactuator," in text:
                    config = {}
                    for key in ("motor_ids", "max_actuation_speed"):
                        match = re.search(repr(key) + r":\s*([^\n]+)", text)
                        if match:
                            try:
                                config[key] = ast.literal_eval(
                                    match[1].rstrip().rstrip(",")
                                )
                            except (ValueError, SyntaxError):
                                pass
                    config_values(config)
                if scope.endswith(".myactuator"):
                    if "Received actuation command:" in text:
                        context[scope] = (None, False)
                    match = re.search(r"Set actuation to (\{.*\})\.", text)
                    if match:
                        try:
                            command = ast.literal_eval(match[1])
                            if isinstance(command, dict):
                                context[scope] = (command, True)
                        except (ValueError, SyntaxError):
                            context[scope] = (None, False)
                    if "Too many attempts to set actuation" in text:
                        context[scope] = (None, "failed")
                continue
            if event.get("kind") != "metric" or not isinstance(payload, dict):
                continue
            for key, value in payload.items():
                match = re.fullmatch(r"myactuator/command_speed_(\d+)", key)
                if not match:
                    continue
                stamp = event.get("extra.custom_step", {})
                stamp = stamp.get("time") if isinstance(stamp, dict) else None
                step = event.get("step")
                if (
                    not isinstance(stamp, (int, float))
                    or isinstance(stamp, bool)
                    or not math.isfinite(stamp)
                    or type(step) is not int
                ):
                    uncertain.add(scope)
                    continue
                group = groups.setdefault(
                    (scope, step),
                    {
                        "time": float(stamp),
                        "values": {},
                        "invalid": False,
                        "context": context.get(scope, (None, False)),
                        "step": step,
                        "scope": scope,
                    },
                )
                index = int(match[1])
                if index in group["values"] or group["time"] != stamp:
                    group["invalid"] = True
                if (
                    type(value) not in (int, float)
                    or not math.isfinite(value)
                    or abs(value) > 1
                ):
                    group["invalid"] = True
                group["values"][index] = value
    scale = dict(next(iter(scales))) if len(scales) == 1 else None
    order = next(iter(explicit_orders)) if len(explicit_orders) == 1 else None
    # Keep historical role labels only for the complete default layout.
    motor_ids = (
        sorted(scale)
        if scale is not None
        else sorted(
            {mid for mapping in scales for mid, _ in mapping}
            | {mid for ordering in explicit_orders for mid in ordering}
        )
    )
    if not motor_ids:
        motor_ids = [2, 6, 8, 20]  # Legacy logs without configuration.
    command_fields = (
        COMMAND_RPM_FIELDS
        if motor_ids == [2, 6, 8, 20]
        else tuple(f"motor{mid}_command_rpm" for mid in motor_ids)
    )
    timelines = {}
    for (scope, _), group in groups.items():
        command, successful = group["context"]
        values = group["values"]
        group["status"] = "matched_logging_time"
        if group["invalid"] or set(values) != set(range(len(values))):
            group["status"] = "ambiguous_command_batch"
        elif successful == "failed":
            group["status"] = "failed_command_application"
        elif command is not None and successful:
            entries = list(command.items())
            if len(entries) != len(values) or any(
                values[i] != v for i, (_, v) in enumerate(entries)
            ):
                group["status"] = "ambiguous_motor_order"
            else:
                group["command"] = dict(entries)
        elif order is not None and len(order) == len(values):
            group["command"] = dict(
                zip(order, (values[i] for i in range(len(values))))
            )
            group["status"] = "application_unverified"
        else:
            group["status"] = "missing_motor_order_or_application_evidence"
        if group["status"] in (
            "matched_logging_time",
            "application_unverified",
        ):
            if scale is None:
                group["status"] = "missing_or_conflicting_rpm_scale"
            elif not all(mid in group["command"] for mid in motor_ids):
                group["status"] = "missing_motor_command"
            else:
                group["rpm"] = [
                    group["command"][mid] * scale[mid] for mid in motor_ids
                ]
        timelines.setdefault(scope, []).append(group)
    for scope, batches in timelines.items():
        batches.sort(key=lambda batch: batch["time"])
        duplicates = Counter(batch["time"] for batch in batches)
        for batch in batches:
            if duplicates[batch["time"]] > 1:
                batch["status"] = "ambiguous_command_timestamp"
                batch.pop("rpm", None)
        timelines[scope] = ([batch["time"] for batch in batches], batches)
    return {
        "timelines": timelines,
        "uncertain": uncertain,
        "command_fields": command_fields,
    }


def control_row(
    root: Path, pair: dict, index: int, paths: list[str], controls: dict
) -> dict:
    """Associate by shared episode logging time, never camera exposure time."""
    stamp = pair["times_s"][0]
    row: dict[str, Any] = dict.fromkeys(
        [field for field in CONTROLS_FIELDS if field not in COMMAND_RPM_FIELDS]
        + list(controls["command_fields"]),
        "",
    )
    row.update(
        run_id=root.name,
        pair_id=f"pair_{index:06d}",
        image1_path=paths[0],
        image2_path=paths[1],
        image_pair_timestamp_s=stamp if stamp is not None else "",
        image2_logging_timestamp_s=(
            pair["times_s"][1] if pair["times_s"][1] is not None else ""
        ),
        timestamp_basis="episode_logging_time_not_acquisition_or_application",
    )
    scope_match = re.fullmatch(
        r"flowgames\.episode(\d+)\.vision", pair["scope"]
    )
    if stamp is None or scope_match is None:
        row["status"] = "missing_or_incomparable_image_timestamp"
        return row
    scope = f"flowgames.episode{scope_match[1]}.myactuator"
    if scope in controls["uncertain"]:
        row["status"] = "untimed_commands_in_episode"
        return row
    times, batches = controls["timelines"].get(scope, ([], []))
    position = bisect_right(times, stamp) - 1
    if position < 0:
        row["status"] = "no_preceding_logged_command"
        return row
    batch = batches[position]
    row.update(
        command_timestamp_s=batch["time"],
        image_minus_command_s=stamp - batch["time"],
        command_scope=scope,
        command_step=batch["step"],
        status=batch["status"],
    )
    if "rpm" in batch:
        for field, rpm in zip(controls["command_fields"], batch["rpm"]):
            row[field] = rpm
    return row


def write_dataset(output: Path, runs: list[dict]) -> Path:
    """Atomically publish a ZIP, leaving every source recording untouched."""
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "pairing": (
            "same scope, consecutive Goggles steps; "
            "source index is image1 occurrence"
        ),
        "timebase": "logged episode-relative seconds, not exposure timestamps",
        "runs": [],
    }
    # Publish only a finished ZIP; never overwrite an existing dataset.
    with tempfile.TemporaryDirectory(dir=output.parent) as staging:
        temporary = Path(staging) / "dataset.zip"
        csv_buffer = io.StringIO(newline="")
        command_fields = list(
            dict.fromkeys(
                field
                for run in runs
                for field in run["controls"]["command_fields"]
            )
        )
        fields = list(CONTROLS_FIELDS)
        start = fields.index(COMMAND_RPM_FIELDS[0])
        fields[start : start + len(COMMAND_RPM_FIELDS)] = command_fields
        csv_writer = csv.DictWriter(csv_buffer, fieldnames=fields)
        csv_writer.writeheader()
        with zipfile.ZipFile(
            temporary, "w", compression=zipfile.ZIP_STORED
        ) as archive:
            for run in runs:
                root, folder, pairs = run["root"], run["folder"], run["pairs"]
                records = []
                controls = run["controls"]
                statuses = Counter()
                for index, pair in enumerate(pairs, 1):
                    destinations = []
                    for camera, path in enumerate(pair["files"], 1):
                        destination = (
                            f"{folder}/pair_{index:06d}_image{camera}.png"
                        )
                        archive.write(path, destination)
                        destinations.append(destination)
                    row = control_row(root, pair, index, destinations, controls)
                    csv_writer.writerow(row)
                    statuses[row["status"]] += 1
                    records.append(
                        {
                            key: value
                            for key, value in pair.items()
                            if key != "files"
                        }
                        | {"output_paths": destinations}
                    )
                for status, count in statuses.items():
                    if status != "matched_logging_time":
                        warn(
                            f"{root.name}: controls.csv: "
                            f"{count} pairs: {status}"
                        )
                print(f"{root.name}: control annotations {dict(statuses)}")
                record = {
                    **run["metadata"],
                    "run": root.name,
                    "source_directory": str(root),
                    "pairs": len(pairs),
                    "images": 2 * len(pairs),
                    "records": records,
                }
                trajectory = run.get("trajectory")
                if trajectory is not None:
                    destination = f"{folder}/{trajectory.name}"
                    archive.write(trajectory, destination)
                    record["trajectory_path"] = destination
                manifest["runs"].append(record)
            archive.writestr("controls.csv", csv_buffer.getvalue())
            archive.writestr(
                "manifest.json", json.dumps(manifest, indent=2) + "\n"
            )
        os.link(temporary, output)
    return output


def export_image_collection(
    root: Path, trajectory: Path, motor_config: dict
) -> Path:
    """Export one finalized collection using its executed motor configuration.

    Commands are actual logged vectors. The replay pipeline fixes their order;
    absent application evidence remains explicitly marked as unverified.
    """
    root = root.resolve()
    trajectory = trajectory.resolve()
    if trajectory.suffix.lower() != ".npz" or not trajectory.is_file():
        raise ValueError("Executed NPZ trajectory is missing")
    pairs, _ = read_pairs(root)
    if not pairs:
        raise ValueError("No complete recorded image pairs; no ZIP written")
    controls = read_controls(
        root,
        [],
        {**motor_config, "command_motor_ids": motor_config["motor_ids"]},
    )
    return write_dataset(
        root / "dataset.zip",
        [
            {
                "root": root,
                "folder": root.name,
                "pairs": pairs,
                "controls": controls,
                "trajectory": trajectory,
                "metadata": {
                    "motor_ids": motor_config["motor_ids"],
                    "max_actuation_speed": motor_config["max_actuation_speed"],
                },
            }
        ],
    )


def main() -> int:  # noqa: PLR0912, PLR0915 - legacy selection CLI
    """Select complete source pairs and copy their original PNG bytes."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Destination ZIP; existing files are never overwritten.",
    )
    parser.add_argument(
        "--run",
        action="append",
        nargs=3,
        required=True,
        metavar=("DIRECTORY", "CYL2_HZ", "CYL6_HZ"),
        help="Repeat per run; frequencies or auto for recorded metadata.",
    )
    parser.add_argument(
        "--settings",
        action="append",
        nargs=5,
        default=[],
        metavar=(
            "RUN_NAME",
            "PROP8_RPM",
            "PROP20_RPM",
            "CYL2_AMP_RPM",
            "CYL6_AMP_RPM",
        ),
        help="Historical RPM values; use auto for recorded metadata.",
    )
    parser.add_argument(
        "--metadata",
        action="append",
        nargs=2,
        default=[],
        metavar=("RUN_NAME", "JSON_FILE"),
        help="Additional recorded JSON configuration snapshot.",
    )
    parser.add_argument(
        "--pairs",
        action="append",
        nargs=2,
        default=[],
        metavar=("RUN_NAME", "INDICES"),
        help="Select whole pairs, e.g. 1-10,15; run directory basename.",
    )
    parser.add_argument(
        "--time",
        action="append",
        nargs=3,
        default=[],
        metavar=("RUN_NAME", "START_S", "END_S"),
        help="Select by image1 logged episode time in [START, END).",
    )
    args = parser.parse_args()
    try:
        runs = []
        names = set()
        for directory, f2, f6 in args.run:
            root = Path(directory).resolve()
            if root.name in names:
                raise ValueError(
                    f"duplicate run name: {root.name}; "
                    "select distinct directory names"
                )
            if not re.fullmatch(r"[A-Za-z0-9_.-]+", root.name):
                raise ValueError(f"unsafe run name: {root.name}")
            names.add(root.name)
            runs.append((root, f2, f6))
        overrides = {}
        metadata = {}
        for name, p8, p20, a2, a6 in args.settings:
            if name in overrides:
                raise ValueError(f"duplicate --settings for {name}")
            overrides[name] = dict(
                zip(
                    (
                        "prop8_rpm",
                        "prop20_rpm",
                        "cyl2_amplitude_rpm",
                        "cyl6_amplitude_rpm",
                    ),
                    (p8, p20, a2, a6),
                )
            )
        for name, path in args.metadata:
            metadata.setdefault(name, []).append(Path(path))
        selections: dict[str, set[int]] = {}
        intervals: dict[str, list[tuple[float, float]]] = {}
        for name, spec in args.pairs:
            selections.setdefault(name, set()).update(indices(spec))
        for name, start, end in args.time:
            lower, upper = float(start), float(end)
            if (
                not math.isfinite(lower)
                or not math.isfinite(upper)
                or lower < 0
                or upper <= lower
            ):
                raise ValueError(f"invalid time interval: {name} {start} {end}")
            intervals.setdefault(name, []).append((lower, upper))
        unknown = (
            selections.keys()
            | intervals.keys()
            | overrides.keys()
            | metadata.keys()
        ) - names
        if unknown:
            raise ValueError(
                f"selection refers to unselected run(s): {sorted(unknown)}"
            )
        prepared = []
        total = 0
        for root, f2, f6 in runs:
            settings, provenance = resolve_settings(
                root,
                {**overrides.get(root.name, {}), "cyl2_hz": f2, "cyl6_hz": f6},
                metadata.get(root.name, []),
            )
            pairs, source_count = read_pairs(root)
            requested = selections.get(root.name)
            if requested and max(requested) > source_count:
                warn(
                    f"{root.name}: requested indices "
                    f"beyond {source_count} source pairs"
                )
            selected = []
            for pair in pairs:
                if (
                    requested is not None
                    and pair["source_index"] not in requested
                ):
                    continue
                if root.name in intervals:
                    timestamp = pair["times_s"][0]
                    if timestamp is None:
                        warn(
                            f"{root.name}: pair {pair['source_index']} "
                            "has no elapsed timestamp; excluded"
                        )
                        continue
                    if not any(
                        start <= timestamp < end
                        for start, end in intervals[root.name]
                    ):
                        continue
                selected.append(pair)
            if not selected:
                warn(f"{root.name}: selection contains no complete pairs")
            prepared.append((root, settings, provenance, selected))
            total += len(selected)
        if not total:
            raise ValueError("no complete pairs selected; no ZIP written")
        write_dataset(
            args.output,
            [
                {
                    "root": root,
                    "folder": f"{configuration_folder(settings)}/{root.name}",
                    "pairs": pairs,
                    "controls": read_controls(
                        root, metadata.get(root.name, [])
                    ),
                    "metadata": {
                        "cylinder_frequencies_hz": {
                            "2": settings["cyl2_hz"],
                            "6": settings["cyl6_hz"],
                        },
                        "cylinder_amplitudes_rpm": {
                            "2": settings["cyl2_amplitude_rpm"],
                            "6": settings["cyl6_amplitude_rpm"],
                        },
                        "propeller_speeds_rpm": {
                            "8": settings["prop8_rpm"],
                            "20": settings["prop20_rpm"],
                        },
                        "parameter_sources": provenance,
                    },
                }
                for root, settings, provenance, pairs in prepared
            ],
        )
        print(f"ZIP: {args.output} ({total} pairs, {total * 2} images)")
        return 0
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
