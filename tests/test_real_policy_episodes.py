import csv
import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from boost.teleop.path_streaming.real_policy_episodes import PolicyEpisodeRecorder, boundary_frame
from boost.teleop.path_streaming.real_policy_metrics import (
    NS,
    REVIEW_FIELDS,
    evaluate_trials,
    read_trials,
    recorded_trials,
)


def frame(capture_ns, receive_ns, sequence):
    image = np.zeros((10, 12, 3), dtype=np.uint8)
    image[:5, :6] = 255
    return SimpleNamespace(
        sequence=sequence, capture_monotonic_time_ns=capture_ns,
        receive_monotonic_ns=receive_ns, capture_wall_time_us=sequence, bgr=image,
    )


def map_clock(_name, sample, _now):
    return sample.capture_monotonic_time_ns, 0


def test_boundary_frame_keeps_pre_stop_image_and_tracks_timestamp_fallback():
    before = frame(NS - 30_000_000, NS + 10_000_000, 1)
    after = frame(NS + 1, NS + 10_000_000, 2)
    assert boundary_frame([before, after], "head_camera", NS, NS + 11_000_000, map_clock)[0] is before

    def no_sync(_name, _frame, _now):
        raise ValueError("clock offline")

    chosen, metadata = boundary_frame([before], "right_wrist_camera", NS, NS + 11_000_000, no_sync)
    assert chosen is None
    chosen, metadata = boundary_frame([before], "right_wrist_camera", NS + 20_000_000,
                                      NS + 20_000_000, no_sync)
    assert chosen is before and metadata["time_basis"] == "thor_receive"
    assert boundary_frame([before], "head_camera", 2 * NS, 2 * NS, map_clock)[0] is None


def test_policy_g_z_saves_images_and_keeps_unreviewed_episodes(tmp_path):
    frames = []
    recorder = PolicyEpisodeRecorder(tmp_path, ("head_camera", "right_wrist_camera"),
                                     lambda: (frames, frames), map_clock, 180)
    g = recorder.started_ns + NS
    z = g + 4 * NS
    try:
        stale = {"mode": "policy", "session": "old", "episode_start_ns": recorder.started_ns - 1}
        recorder.observe(stale, recorder.started_ns)
        frames[:] = [frame(g - 40_000_000, g - 30_000_000, 1)]
        recorder.observe({"mode": "policy", "session": "a", "episode_start_ns": g}, g + 10_000_000)
        frames[:] = [frame(z - 40_000_000, z - 30_000_000, 2), frame(z + 1, z + 2, 3)]
        stopped = {"mode": "return_ready", "last_episode_end": {
            "session": "a", "start_ns": g, "end_ns": z, "end_reason": "return_ready", "end_key": "z",
        }}
        recorder.observe(stopped, z + 20_000_000)
        recorder.observe(stopped, z + 40_000_000)

        # The latest-value socket can skip the start feedback for a very short trial.
        g2, z2 = z + NS, z + NS + 60_000_000
        frames[:] = [frame(g2 - 30_000_000, g2 - 20_000_000, 4)]
        recorder.observe({"mode": "return_ready", "last_episode_end": {
            "session": "b", "start_ns": g2, "end_ns": z2, "end_reason": "return_ready", "end_key": "z",
        }}, z2 + 10_000_000)
    finally:
        recorder.close()

    events = [json.loads(line) for line in (tmp_path / "episodes.jsonl").read_text().splitlines()]
    assert [(r["session"], r["type"]) for r in events] == [
        ("a", "episode_start"), ("a", "episode_end"), ("b", "episode_start"), ("b", "episode_end"),
    ]
    assert events[1]["images"]["head_camera"]["sequence"] == 2
    trials = recorded_trials(tmp_path)
    assert trials[0]["elapsed_s"] == 4.0
    assert cv2.imread(trials[0]["start_head"])[-2, -2].mean() > 240
    assert cv2.imread(trials[0]["start_wrist"])[1, 1].mean() > 240
    assert evaluate_trials(trials, (2., 10.))["success_rate_bounds"] == [0., 1.]

    review = tmp_path / "episode_review.csv"
    with review.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=REVIEW_FIELDS)
        writer.writeheader()
        writer.writerow({**trials[0], "outcome": "success"})
    partial = read_trials(review, [], trials)[tmp_path.name]
    assert evaluate_trials(partial, (2., 10.))["success_rate"] is None
    with review.open("a", newline="") as stream:
        csv.DictWriter(stream, fieldnames=REVIEW_FIELDS).writerow({**trials[1], "outcome": "failure"})
    result = evaluate_trials(read_trials(review, [], trials)[tmp_path.name], (2., 10.))
    assert result["success_rate"] == .5
    assert result["normalized_efficiency_gsr"] == .75

    with review.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=REVIEW_FIELDS)
        writer.writeheader()
        writer.writerow({**trials[0], "end_ns": z + 1, "outcome": "success"})
    with pytest.raises(ValueError, match="recorded trial boundary"):
        read_trials(review, [], trials)
