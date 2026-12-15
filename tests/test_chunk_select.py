from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from boost.perception.policy_learning.chunk_select import chunk_pads, select_continuous
from boost.perception.policy_learning.diag_chunk_tempo import _jump_values
from boost.perception.policy_learning.v2_absolute import matrix_to_rotation6
from boost.teleop.path_streaming.gc_v2_policy_source import LivePolicyVision, parse_args


RAW_TRACK = ("--policy", "gc_v3", "--executor", "track", "--motion-profile", "raw", "--check-artifacts")


def chunk_at(x_mm):
    chunk = np.tile([0., 0., 0., 1., 0., 0., 0., 1., 0., 5.4], (5, 1))
    chunk[:, 0] = np.asarray(x_mm) / 1000.
    return chunk


def test_selection_matches_hand_interpolation():
    x = 5 * np.arange(5)
    third = chunk_at(x + 4)
    third[:, 1] = .004
    samples = np.stack((chunk_at(x + 4), chunk_at(x + 1), third))
    result = select_continuous(samples, chunk_at(x), chunk_at(x), .04, np.zeros(3))

    assert result["index"] == 1
    assert result["mode"] == "continuity"
    assert result["dt_ms"] == 40.
    assert result["overlap_k"] == [0, 1, 2, 3]
    np.testing.assert_allclose(result["score_mm"], [3., 0., 5.], atol=1e-9)
    assert result["J_zero_mm"] == pytest.approx(1., abs=1e-9)


@pytest.mark.parametrize(("dt_s", "overlap"), [(0., [0, 1, 2, 3, 4]), (.16, [0, 1, 2, 3]), (.8, [0]), (.84, [])])
def test_overlap_window(dt_s, overlap):
    chunk = chunk_at(0)
    result = select_continuous(chunk[None], chunk, chunk, dt_s, np.zeros(3))
    assert result["overlap_k"] == overlap
    assert result["mode"] == ("continuity" if overlap else "first")


@pytest.mark.parametrize(("previous", "dt_s"), [(None, .16), (chunk_at(100), -.04), (chunk_at(100), .84)])
def test_first_uses_zero_reference(previous, dt_s):
    zero = chunk_at(15)
    samples = np.stack([chunk_at(20), chunk_at(16), chunk_at(12)])
    result = select_continuous(samples, zero, previous, dt_s, np.zeros(3))
    assert result["mode"] == "first"
    assert result["index"] == 1
    assert result["overlap_k"] == []
    assert result["J_zero_mm"] is None
    np.testing.assert_allclose(result["score_mm"], [5., 1., 3.], atol=1e-9)


@pytest.mark.parametrize("delta_rows", [1, 4])
def test_random_chunks_match_diagnostic_jump(delta_rows):
    rng = np.random.default_rng(25)
    chunks = rng.normal(size=(5, 5, 10)) * .1
    chunks[..., 3:9] = matrix_to_rotation6(Rotation.random(25, random_state=rng).as_matrix()).reshape(5, 5, 6)
    offset = np.array([.11, -.02, .01])
    prev, zero, *samples = chunks
    result = select_continuous(samples, zero, prev, delta_rows * .04, offset)
    expected = _jump_values(
        np.broadcast_to(chunk_pads(prev, offset), (4, 5, 3)) * 1000.,
        chunk_pads(chunks[1:], offset) * 1000., delta_rows, start_offset=0,
    )
    np.testing.assert_allclose(result["score_mm"], expected[1:], rtol=0, atol=1e-9)
    assert result["J_zero_mm"] == pytest.approx(expected[0], abs=1e-9)


@pytest.mark.parametrize("flow_hz", ["5", "6.25", "8.33"])
def test_cli_accepts_continuity_on_raw_fast_track(flow_hz):
    args = parse_args([*RAW_TRACK, "--chunk-select", "continuity", "--flow-hz", flow_hz])
    assert (args.chunk_select_n, args.chunk_select_noise, args.chunk_select_seed) == (16, 1., 0)
    assert args.flow_hz == float(flow_hz)
    assert parse_args(RAW_TRACK).chunk_select == "off"


@pytest.mark.parametrize("override", [
    ("--policy", "bc_v3"), ("--executor", "wp0"), ("--track-hz", "25"), ("--motion-profile", "direct"),
    ("--chunk-select-n", "0"), ("--chunk-select-noise", "nan"), ("--chunk-select-seed", "-1"),
])
def test_cli_rejects_unsupported_chunk_selection(override):
    with pytest.raises(SystemExit) as exc:
        parse_args([*RAW_TRACK, "--chunk-select", "continuity", *override])
    assert exc.value.code == 2


def test_live_vision_off_preserves_single_prediction(tmp_path):
    state, previous, action = np.zeros(220), np.zeros(7), chunk_at(23)
    inference = SimpleNamespace(state=Mock(return_value=state), predict=Mock(return_value=action),
                                sample_v3=Mock(side_effect=AssertionError("unexpected sampling")))
    vision = LivePolicyVision(inference, 0, tmp_path / "preview.png")
    frames = [SimpleNamespace(sequence=11, capture_monotonic_time_ns=100)] * 2
    vision.key = (0, ((11, 100), (11, 100)))
    result = vision.predict(frames, None, previous, True, 0, select_input=None)
    assert result[1] is action
    assert result[-1] is None and len(result) == 8
    inference.predict.assert_called_once_with(state, previous, True)
    inference.sample_v3.assert_not_called()


def test_live_vision_batches_scaled_noise_and_returns_selected_sample(tmp_path):
    state, previous = np.arange(220), np.zeros(7)
    candidates = np.stack([chunk_at(0), chunk_at(5), chunk_at(30), chunk_at(12)])
    inference = SimpleNamespace(state=Mock(return_value=state), predict=Mock(),
                                sample_v3=Mock(return_value=candidates))
    vision = LivePolicyVision(inference, 0, tmp_path / "preview.png", chunk_select_noise=.5)
    frames = [SimpleNamespace(sequence=11, capture_monotonic_time_ns=100)] * 2
    vision.key = (0, ((11, 100), (11, 100)))
    eps = np.arange(150, dtype=np.float32).reshape(3, 50)
    select_input = eps, (chunk_at(30), 0), 160_000_000, np.zeros(3)
    result = vision.predict(frames, None, previous, False, 0, select_input=select_input)

    args, kwargs = inference.sample_v3.call_args
    np.testing.assert_array_equal(args[0], np.repeat(state[None], 4, axis=0))
    np.testing.assert_array_equal(kwargs["initial"], np.vstack((np.zeros((1, 50)), .5 * eps)))
    assert kwargs["initial"].dtype == np.float32
    assert result[-1]["index"] == 1
    assert result[-1]["J_sel_mm"] == 0.
    np.testing.assert_array_equal(result[-1]["zero_chunk"], candidates[0])
    np.testing.assert_array_equal(result[1], candidates[2])
    inference.predict.assert_not_called()
