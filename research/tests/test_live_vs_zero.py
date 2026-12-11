"""The Live-vs-Zero study's release schedule and decision rule.

The release must reduce to the live-vs-window study's at chunk 1, never hand a
frame over before its chunk could have run, and the decision must pick the
cheapest arm only among those shown non-inferior and inside the usable guard.
"""

from __future__ import annotations

import numpy as np
import pytest

from eval import live_vs_zero as study
from eval.live_vs_window import BLOCK, FPS, LIVE_COST, frontend_future, live_stream


@pytest.mark.parametrize("rate", [22050, 44100])
def test_chunk_one_is_the_registered_live_release(rate):
    logits = np.linspace(-3, 3, 777).astype(np.float32)
    data = {"live": logits, "rate": np.array(rate), "samples": np.array(777 * rate // FPS)}
    values, times, emit = live_stream(data)
    t, e = study.chunk_release(len(logits), rate, 1, LIVE_COST, 1)
    np.testing.assert_array_equal(t, times)
    np.testing.assert_array_equal(e, emit)


@pytest.mark.parametrize("chunk", [2, 4])
def test_a_chunk_is_released_together_once_its_last_frame_has_run(chunk):
    rate, cost, frames = 44100, 0.007, 403
    times, emit = study.chunk_release(frames, rate, 3, cost, chunk)
    np.testing.assert_allclose(times, (np.arange(frames) + 3) / FPS)
    for start in range(0, frames, chunk):
        block = emit[start:start + chunk]
        assert (block == block[0]).all()
        last = min(start + chunk, frames) - 1
        ready = last / FPS + frontend_future(rate) + cost
        assert block[0] * BLOCK / rate >= ready - 1e-9
        assert (block[0] - 1) * BLOCK / rate < ready
    assert (np.diff(emit) >= 0).all()


def test_a_larger_chunk_never_releases_a_frame_earlier():
    rate, frames = 22050, 500
    _, one = study.chunk_release(frames, rate, 1, 0.006, 1)
    _, four = study.chunk_release(frames, rate, 1, 0.006, 4)
    assert (four >= one).all()


def _scores(values):
    return {f"x{i}": float(v) for i, v in enumerate(values)}


def test_the_cheapest_non_inferior_arm_inside_the_guard_is_chosen(monkeypatch):
    monkeypatch.setattr(study, "COST", {("live", 1): 0.006, ("live", 2): 0.008,
                                        ("live", 4): 0.010, ("zero", 1): 0.004,
                                        ("zero", 2): 0.0044, ("zero", 4): 0.007})
    rng = np.random.default_rng(0)
    base = rng.uniform(0.5, 0.9, 200)
    f = {arm: _scores(base + rng.normal(0, 0.01, 200)) for arm in study.ARMS}
    f["zero_k4"] = _scores(base - 0.10)                       # clearly worse: not eligible
    tests = {arm: study.noninferior(f[arm], f[study.REFERENCE])
             for arm in study.ARMS if arm != study.REFERENCE}
    study.holm(tests, alpha=study.ALPHA)
    assert not tests["zero_k4"]["holm_significant"]
    usable = {arm: 0.6 for arm in study.ARMS}
    decision = study.choose({}, usable, tests)
    assert decision["chosen"] == "zero_k2"                    # 2.2 ms a frame, the cheapest left

    usable["zero_k2"] = 0.5                                   # outside the guard
    decision = study.choose({}, usable, tests)
    assert decision["chosen"] == "live_k4"                    # 2.5 ms, the next
    assert "zero_k2" in decision["guarded_out"]


def test_with_nothing_non_inferior_the_reference_stays(monkeypatch):
    monkeypatch.setattr(study, "COST", {key: 0.001 for key in study.COST})
    base = np.full(100, 0.8)
    f = {arm: _scores(base - 0.1) for arm in study.ARMS}
    f[study.REFERENCE] = _scores(base)
    tests = {arm: study.noninferior(f[arm], f[study.REFERENCE])
             for arm in study.ARMS if arm != study.REFERENCE}
    study.holm(tests, alpha=study.ALPHA)
    decision = study.choose({}, {arm: 0.6 for arm in study.ARMS}, tests)
    assert decision == {"eligible": [study.REFERENCE], "chosen": study.REFERENCE,
                        "guarded_out": []}
