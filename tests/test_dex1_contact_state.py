from __future__ import annotations

import pytest

from boost.control.dex1.contact_state import Dex1ContactStateEstimator


def test_measured_minus_command_error_sign_sets_contact_only_when_positive() -> None:
    estimator = Dex1ContactStateEstimator()
    estimator.update_command(1.0, 0.0)
    estimator.update_state(0.9, 0.0, 0.0, 0.0)
    assert estimator.snapshot(0.01)["contact"] == [False]

    estimator.update_state(1.13, 0.0, 0.0, 0.02)
    estimator.update_state(1.13, 0.0, 0.0, 0.121)
    snapshot = estimator.snapshot(0.121)
    assert snapshot["err"] == pytest.approx([0.13])
    assert snapshot["contact_raw"] == [True]
    assert snapshot["contact"] == [True]


def test_hysteresis_keeps_contact_between_on_and_off_thresholds() -> None:
    estimator = Dex1ContactStateEstimator()
    estimator.update_command(1.0, 0.0)
    estimator.update_state(1.13, 0.0, 0.0, 0.0)
    estimator.update_state(1.13, 0.0, 0.0, 0.101)
    assert estimator.snapshot(0.101)["contact"] == [True]

    estimator.update_state(1.08, 0.0, 0.0, 0.12)
    assert estimator.snapshot(0.12)["contact"] == [True]
    estimator.update_state(1.05, 0.0, 0.0, 0.13)
    estimator.update_state(1.05, 0.0, 0.0, 0.231)
    assert estimator.snapshot(0.231)["contact"] == [False]


def test_contact_shorter_than_debounce_duration_is_ignored() -> None:
    estimator = Dex1ContactStateEstimator()
    estimator.update_command(1.0, 0.0)
    estimator.update_state(1.2, 0.0, 0.0, 0.0)
    estimator.update_state(1.2, 0.0, 0.0, 0.08)
    estimator.update_state(1.0, 0.0, 0.0, 0.09)
    estimator.update_state(1.0, 0.0, 0.0, 0.20)
    assert estimator.snapshot(0.20)["contact"] == [False]
    assert estimator.summary(0.20)["gripper"]["contact_intervals"] == 0


@pytest.mark.parametrize("stale_source", ("command", "state"))
def test_stale_command_or_state_disables_contact(stale_source: str) -> None:
    estimator = Dex1ContactStateEstimator()
    estimator.update_command(1.0, 0.0)
    estimator.update_state(1.2, 0.0, 0.0, 0.0)
    if stale_source == "command":
        estimator.update_state(1.2, 0.0, 0.0, 0.251)
    else:
        estimator.update_command(1.0, 0.251)
    snapshot = estimator.snapshot(0.251)
    assert snapshot["available"] is False
    assert snapshot["contact"] == [None]


def test_summary_accumulates_contact_intervals_and_time() -> None:
    estimator = Dex1ContactStateEstimator()
    estimator.update_command(1.0, 0.0)
    estimator.update_state(1.2, 0.0, 0.0, 0.0)
    estimator.update_state(1.2, 0.0, 0.0, 0.101)
    estimator.update_state(1.0, 0.0, 0.0, 0.2)
    estimator.update_state(1.0, 0.0, 0.0, 0.301)

    summary = estimator.summary(0.4)
    assert summary["gripper"]["contact_intervals"] == 1
    assert summary["gripper"]["contact_time_s"] == pytest.approx(0.2)
