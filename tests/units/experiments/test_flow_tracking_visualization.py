"""Exercise incremental indexing, media ownership, and the read-only API."""

import json
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from PIL import Image

from experiments.flow_tracking._recording import RunIndex
from experiments.flow_tracking.visualize import create_app, preprocessing_steps


def metrics(episode, elapsed, top=-1.5, bottom=-1.9, target=-2):
    """Use the same per-frame diagnostic order as the camera logger."""
    values = dict(
        elapsed_s=elapsed,
        target=target,
        bottom_target=-2,
        top_measured=top,
        bottom_measured=bottom,
    )
    return [
        {
            "kind": "metric",
            "scope": f"flowgames.episode{episode}.vision",
            "payload": {f"vision/reference/{key}": value},
        }
        for key, value in values.items()
    ]


def media(episode, path, timestamp=0.1, name="vision/image_pair"):
    """Build a media event with the on-disk logger field names."""
    return {
        "kind": "vector_field",
        "scope": f"flowgames_payloads.episode{episode}.vision",
        "payload": path,
        "extra.name": name,
        "extra.custom_step": {"time": timestamp},
    }


class DashboardTests(unittest.TestCase):
    """Check saved episode reports and media through their HTTP API."""

    def setUp(self):
        """Create an isolated run directory and HTTP test client."""
        self.temp = tempfile.TemporaryDirectory(prefix="flow-dashboard-test-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.log = self.root / "log.jsonl"
        self.log.touch()
        self.index = RunIndex(self.root)
        self.client = create_app(self.index).test_client()

    def append(self, events):
        """Append complete events using the JSONL recording format."""
        with self.log.open("ab") as stream:
            stream.write(
                b"".join(json.dumps(e).encode() + b"\n" for e in events)
            )

    def report(self):
        """Load the report and reject unsuccessful responses."""
        response = self.client.get("/api/report?times=0.1")
        assert (
            response.status_code == 200
        ), "A valid report request must succeed."
        return response.get_json()

    def episode(self, number):
        """Find one episode in a newly requested report."""
        return next(
            ep for ep in self.report()["episodes"] if ep["number"] == number
        )

    def drain(self):
        """Read all complete records through the report API."""
        self.report()

    def test_partial_writes_are_resumed_and_frames_are_not_mixed(self):
        """Resume partial log writes without mixing or repeating samples."""
        events = metrics(3, 0.1) + metrics(3, 30.1, top=-0.2, target=0)
        content = b"".join(json.dumps(e).encode() + b"\n" for e in events)
        self.log.write_bytes(content[:-15])
        self.drain()
        assert (
            self.episode(3)["samples"] == 1
        ), "An incomplete trailing sample must wait."
        with self.log.open("ab") as stream:
            stream.write(content[-15:])
        self.drain()
        episode = self.episode(3)
        assert episode["series"] == [
            [0.1, -1.5, -1.9, -2, -2],
            [30.1, -0.2, -1.9, 0, -2],
        ], "Each completed sample must keep its own measurements and targets."
        assert episode["top_mae"] == pytest.approx(
            0.35, abs=5e-8, rel=0
        ), "Upper MAE must use the recorded upper reference."
        assert episode["bottom_mae"] == pytest.approx(
            0.1, abs=5e-8, rel=0
        ), "Lower MAE must use the recorded lower reference."
        self.drain()
        assert (
            self.episode(3)["samples"] == 2
        ), "Refreshing unchanged logs must not duplicate samples."

    def test_overwritten_image_is_excluded_and_cannot_be_requested(self):
        """Exclude overwritten images and serve their latest surviving owner."""
        path = "image_pair_0.npy"
        np.save(self.root / path, np.full((12, 16, 2), 150, dtype=np.uint8))
        self.append([media(0, path)])
        self.drain()
        old_id = next(iter(self.index.frames))
        self.append([media(1, path)])
        self.drain()
        old = self.episode(0)
        assert (
            old["overwritten"] == 1
        ), "The old episode must report its overwritten image."
        assert (
            old["snapshots"][0]["image_a"] is None
        ), "Overwritten images must not be selected."
        assert (
            self.client.get(f"/api/frames/{old_id}?generation=1").status_code
            == 409
        ), "Stale image URLs must be rejected."
        new_id = self.episode(1)["snapshots"][0]["image_a"]["id"]
        response = self.client.get(
            f"/api/frames/{new_id}?generation=1&channel=1"
        )
        assert (
            response.status_code == 200
        ), "The current owner must remain readable."
        assert (
            response.mimetype == "image/jpeg"
        ), "Image previews must use JPEG."
        assert response.data.startswith(
            b"\xff\xd8"
        ), "The response must contain JPEG bytes."

    def test_flow_uses_acquisition_time_and_preserves_native_orientation(self):
        """Use acquisition time and retain native vector orientation."""
        flow = np.zeros((16, 16, 2), dtype=np.float32)
        flow[:8, :, 0] = -2
        np.save(self.root / "flow.npy", flow)
        self.append(
            [
                media(
                    2,
                    "flow.npy",
                    timestamp=0.2,
                    name="vision/reference_flow/episode2",
                ),
                *metrics(2, 0.15, top=0, bottom=-2, target=0),
            ]
        )
        self.drain()
        frame = self.episode(2)["snapshots"][0]["flow"]
        assert (
            frame["time"] == 0.15
        ), "Flow selection must use acquisition time."
        response = self.client.get(f"/api/frames/{frame['id']}?generation=1")
        assert (
            response.status_code == 200
        ), "Selected flow must remain readable."
        result = response.get_json()
        assert result["vectors"][0][0] == [
            -2,
            0,
        ], "The lower native rows must retain their horizontal velocity."
        assert result["vectors"][-1][0] == [
            0,
            0,
        ], "The upper native rows must retain their horizontal velocity."
        assert (
            result["time"] == 0.15
        ), "The flow response must retain acquisition time."

    def test_paths_are_contained_and_object_arrays_are_never_unpickled(self):
        """Reject escaping paths and arrays requiring pickle deserialization."""
        outside = self.root.parent / (self.root.name + "-outside.npy")
        np.save(outside, np.ones((2, 2, 2), dtype=np.uint8))
        self.addCleanup(outside.unlink)
        (self.root / "escape.npy").symlink_to(outside)
        self.append(
            [
                media(0, str(outside)),
                media(0, "escape.npy"),
                media(0, "../secret.npy"),
            ]
        )
        self.drain()
        assert (
            self.index.frames == {}
        ), "No outside or escaping path may enter the index."
        np.save(
            self.root / "unsafe.npy", np.array([{"unsafe": True}], dtype=object)
        )
        self.append([media(0, "unsafe.npy")])
        self.drain()
        frame_id = next(iter(self.index.frames))
        assert (
            self.client.get(f"/api/frames/{frame_id}?generation=1").status_code
            == 409
        ), "Object arrays must never be unpickled."

    def test_log_replacement_resets_index_and_rejects_stale_frame_urls(self):
        """Reset replaced logs and invalidate old-generation links."""
        self.append(metrics(4, 1))
        self.drain()
        generation = self.index.generation
        replacement = self.root / "new.jsonl"
        replacement.write_text(
            "\n".join(json.dumps(e) for e in metrics(0, 0.1)) + "\n"
        )
        replacement.replace(self.log)
        self.drain()
        assert list(self.index.episodes) == [
            0
        ], "Replacing the log must replace its episode index."
        assert (
            self.index.generation == generation + 1
        ), "Replacing the log must advance the generation."
        assert (
            self.client.get(
                f"/api/frames/0?generation={generation}"
            ).status_code
            == 409
        ), "Old generations must not expose new frames."

    def test_missing_media_and_invalid_parameters_have_useful_responses(self):
        """Return errors for missing media and unsupported requests."""
        self.append([media(0, "missing.npy")])
        self.drain()
        frame_id = next(iter(self.index.frames))
        assert (
            self.client.get(f"/api/frames/{frame_id}?generation=1").status_code
            == 409
        ), "Missing media must return a readable conflict response."
        assert (
            self.client.get(
                f"/api/frames/{frame_id}?generation=1&channel=8"
            ).status_code
            == 409
        ), "Invalid channels must be rejected."
        assert (
            self.client.get("/api/episodes/99").status_code == 404
        ), "Removed episode APIs must not be served."
        assert (
            self.client.post("/api/report").status_code == 405
        ), "The report must be read-only."

    def test_malformed_events_and_incomplete_media_do_not_break_the_index(self):
        """Continue indexing valid metrics around malformed events and media."""
        bad_timing = media(0, "partial.npy")
        bad_timing["extra.custom_step"] = None
        self.append(
            [
                bad_timing,
                {**bad_timing, "scope": None},
                *metrics(0, 0.1),
                media(0, "partial.npy"),
            ]
        )
        (self.root / "partial.npy").write_bytes(b"\x93NUMPY")
        self.drain()
        assert (
            self.episode(0)["samples"] == 1
        ), "Malformed media must not discard valid scalar samples."
        frame_id = next(iter(self.index.frames))
        response = self.client.get(f"/api/frames/{frame_id}?generation=1")
        assert (
            response.status_code == 409
        ), "A partial image file must return a conflict instead of crashing."

    def test_plot_reduction_retains_spikes_and_reference_transitions(self):
        """Reduce traces while preserving peaks and reference transitions."""
        events = []
        for i in range(3000):
            events.extend(
                metrics(
                    0,
                    i / 100,
                    top=7 if i == 1601 else -1,
                    target=-2 if i < 1501 else 0,
                )
            )
        self.append(events)
        self.drain()
        rows = self.episode(0)["series"]
        assert len(rows) < 2400, "Long traces must be reduced for plotting."
        assert [
            16.01,
            7,
            -1.9,
            0,
            -2,
        ] in rows, "Downsampling must retain the measurement spike."
        assert [
            15.0,
            -1,
            -1.9,
            -2,
            -2,
        ] in rows, (
            "Downsampling must retain the sample before a reference transition."
        )
        assert [
            15.01,
            -1,
            -1.9,
            0,
            -2,
        ] in rows, (
            "Downsampling must retain the sample after a reference transition."
        )

    def test_only_the_report_and_media_api_are_served(self):
        """Serve the report assets without obsolete live-view endpoints."""
        for path in ("/", "/static/app.js", "/static/style.css", "/api/report"):
            response = self.client.get(path)
            assert (
                response.status_code == 200
            ), "The report and its assets must be served."
            assert (
                response.headers["Cache-Control"] == "no-store"
            ), "Responses must not be cached across refreshes."
            response.close()
        assert (
            self.report()["episodes"] == []
        ), "An empty log must produce no episode rows."
        assert (
            self.client.get("/api/status").status_code == 404
        ), "The old status API must be removed."
        assert (
            self.client.get("/api/episodes/0").status_code == 404
        ), "The old episode API must be removed."

    def test_report_uses_common_paper_times_and_updates_only_on_request(self):
        """Use common paper times and refresh only on explicit requests."""
        self.append(metrics(0, 1) + metrics(1, 1))
        response = self.client.get("/api/report")
        assert (
            response.status_code == 200
        ), "The default report request must succeed."
        data = response.get_json()
        assert data["times"] == [
            1,
            10,
            20,
            29,
            31,
            33,
            45,
            59,
        ], "Default times must match the paper sequence."
        assert len(data["episodes"]) == 2, "All recorded episodes must appear."
        for episode in data["episodes"]:
            assert [s["requested"] for s in episode["snapshots"]] == data[
                "times"
            ], "Every episode must use the same selected times."
        assert data["palette"][0] == [
            68,
            1,
            84,
        ], "The flow palette must start at the viridis minimum."
        self.append(metrics(2, 1))
        assert (
            len(self.index.episodes) == 2
        ), "Appending records must not trigger a background scan."
        refreshed = self.client.get("/api/report?times=1,15,45").get_json()
        assert (
            len(refreshed["episodes"]) == 3
        ), "An explicit refresh must include the new episode."
        assert refreshed["times"] == [
            1,
            15,
            45,
        ], "Requested times must replace the defaults."

    def test_report_matching_stays_in_phase_and_excludes_overwritten_images(
        self,
    ):
        """Keep matches in the target phase and exclude overwritten images."""
        self.index.phase_period = 30
        for filename in ("before.npy", "after.npy", "pair.npy"):
            np.save(self.root / filename, np.ones((16, 16, 2), dtype=np.uint8))
        self.append(
            [
                media(0, "before.npy", 29.99, "vision/reference_flow/episode0"),
                *metrics(0, 29.99),
                media(0, "after.npy", 30.04, "vision/reference_flow/episode0"),
                *metrics(0, 30.04, target=0),
                media(0, "pair.npy", 30.01),
                media(1, "pair.npy", 30.02),
            ]
        )
        data = self.client.get(
            "/api/report?times=30,45&tolerance=0.1"
        ).get_json()
        selected = data["episodes"][0]["snapshots"][0]
        assert (
            selected["flow"]["time"] == 30.04
        ), "A closer frame from the preceding phase must not be selected."
        assert (
            selected["image_a"] is None
        ), "The old episode must not reuse the new PIV A image."
        assert (
            selected["image_b"] is None
        ), "The old episode must not reuse the new PIV B image."
        assert (
            data["episodes"][0]["snapshots"][1]["flow"] is None
        ), "Missing times must remain explicit gaps."
        assert (
            data["episodes"][1]["snapshots"][0]["image_a"]["time"] == 30.02
        ), "The latest image owner must remain selectable."

    def test_report_stops_at_captured_eof_when_new_records_arrive(self):
        """Bound each report to the log size captured at request start."""
        self.append(metrics(0, 0.1))
        original = self.index.refresh
        appended = False

        def append_during_read(*args, **kwargs):
            nonlocal appended
            if not appended:
                self.append(metrics(1, 0.2))
                appended = True
            return original(*args, **kwargs)

        with patch.object(
            self.index, "refresh", side_effect=append_during_read
        ):
            first = self.client.get("/api/report?times=0.1").get_json()
        assert [e["number"] for e in first["episodes"]] == [
            0
        ], "A report must stop at its captured end of file."
        second = self.client.get("/api/report?times=0.1").get_json()
        assert [e["number"] for e in second["episodes"]] == [
            0,
            1,
        ], "The next refresh must read the newly appended episode."

    def test_reflected_image_keeps_pair_channels_distinct(self):
        """Reflect each exposure without swapping pair channels."""
        pair = np.zeros((32, 32, 2), dtype=np.uint8)
        pair[:16, :, 0] = 255
        pair[16:, :, 1] = 255
        np.save(self.root / "pair.npy", pair)
        self.append([media(0, "pair.npy", 1)])
        data = self.client.get("/api/report?times=1").get_json()
        frame_id = data["episodes"][0]["snapshots"][0]["image_a"]["id"]
        for channel in (0, 1):
            response = self.client.get(
                f"/api/frames/{frame_id}?generation=1&channel={channel}"
            )
            shown = np.asarray(Image.open(BytesIO(response.data)))
            assert int(shown[0, 0]) == (
                255 if channel else 0
            ), "The first display row must reflect the selected exposure."
            assert int(shown[-1, 0]) == (
                0 if channel else 255
            ), "The last display row must reflect the selected exposure."

    def test_preprocessed_exposures_crop_before_scaling_and_reflection(self):
        """Process full-resolution crops while preserving raw previews."""
        steps = [
            dict(
                name="crop_special",
                target_height=16,
                target_width=24,
                fraction_v=0,
                fraction_h=1,
            ),
            dict(name="stretch_contrast", scale=255),
        ]
        config = self.root / ".hydra/config.yaml"
        config.parent.mkdir()
        config.write_text(
            json.dumps(
                dict(
                    vision=dict(
                        ff_estimator_config=dict(config=dict(preprocess=steps))
                    )
                )
            )
        )
        pair = np.full((800, 900, 2), 1000, dtype=np.float32)
        pair[:8, -24:, :] = [300, 400]
        pair[8:16, -24:, :] = [400, 300]
        path = self.root / "pair.npy"
        np.save(path, pair)
        self.append([media(0, "pair.npy")])
        self.drain()
        frame_id = next(iter(self.index.frames))
        url = f"/api/frames/{frame_id}?generation=1"
        raw = self.client.get(url).data
        for channel in (0, 1):
            response = self.client.get(
                f"{url}&channel={channel}&view=preprocessed"
            )
            assert response.status_code == 200, (
                response.get_data(as_text=True)
                if response.is_json
                else "Preprocessed previews must load."
            )
            shown = np.asarray(Image.open(BytesIO(response.data)))
            assert shown.shape == (
                16,
                24,
            ), "The saved crop must precede preview resizing."
            assert int(shown[0, 0]) == (
                0 if channel else 255
            ), "Contrast must use the selected exposure's uncapped crop."
            assert int(shown[-1, 0]) == (
                255 if channel else 0
            ), "Reflection must happen after the asymmetric crop."
        assert (
            self.client.get(url).data == raw
        ), "Preprocessed requests must not replace cached raw previews."
        assert np.array_equal(
            np.load(path), pair
        ), "Previewing must leave recorded pixels unchanged."
        pair[:8, -24:, 0] = 400
        pair[8:16, -24:, 0] = 300
        np.save(path, pair)
        self.drain()
        updated = self.client.get(f"{url}&view=preprocessed")
        shown = np.asarray(Image.open(BytesIO(updated.data)))
        assert (
            int(shown[0, 0]) == 0
        ), "Replacing a frame must invalidate its preprocessed preview."

    def test_preprocessing_recipe_uses_selected_preset_or_explicit_steps(self):
        """Honor preset selection and an explicitly empty preprocessing list."""
        config = self.root / ".hydra/config.yaml"
        config.parent.mkdir()
        settings: dict = dict(flow_estimator="custom")
        steps = [dict(name="stretch_contrast", scale=255)]
        config.write_text(json.dumps(settings))
        with patch(
            "experiments.shared.node_configs.load_estimator_config",
            return_value=dict(config=dict(preprocess=steps)),
        ) as preset:
            assert (
                preprocessing_steps(self.root) == steps
            ), "A run without step overrides must use its selected preset."
            preset.assert_called_once_with("custom")
            settings["vision"] = dict(
                ff_estimator_config=dict(config=dict(preprocess=[]))
            )
            config.write_text(json.dumps(settings))
            assert (
                preprocessing_steps(self.root) == []
            ), "An empty override must disable preprocessing."

    def test_report_rejects_invalid_time_settings(self):
        """Reject invalid times and tolerances before reading log records."""
        for query in (
            "times=nan",
            "times=1,1",
            "times=-1",
            "times=",
            "times=1&tolerance=0",
            "times=1&tolerance=inf",
            "times=1&tolerance=3",
        ):
            assert (
                self.client.get("/api/report?" + query).status_code == 400
            ), "Invalid time settings must return a client error."

    def test_report_keeps_new_episode_qualified_piv_pairs(self):
        """Keep both episode-qualified pairs after their step counters reset."""
        directory = self.root / "vector_fields/vision/image_pair"
        directory.mkdir(parents=True)
        for number in range(2):
            path = directory / f"episode{number}_0.npy"
            np.save(path, np.full((16, 16, 2), 50 + number, dtype=np.uint8))
            self.append(
                [
                    media(
                        number,
                        str(path.relative_to(self.root)),
                        1,
                        f"vision/image_pair/episode{number}",
                    ),
                    *metrics(number, 1),
                ]
            )
        report = self.client.get("/api/report?times=1").get_json()
        assert (
            len(report["episodes"]) == 2
        ), "Both episode recordings must appear."
        for episode in report["episodes"]:
            assert (
                episode["overwritten"] == 0
            ), "Episode-qualified filenames must not count as overwritten."
            snapshot = episode["snapshots"][0]
            assert (
                snapshot["image_a"] is not None
            ), "The first exposure must remain available."
            assert (
                snapshot["image_b"] is not None
            ), "The second exposure must remain available."
            response = self.client.get(
                f"/api/frames/{snapshot['image_a']['id']}?generation=1"
            )
            assert (
                response.status_code == 200
            ), "Every preserved pair must remain readable."
