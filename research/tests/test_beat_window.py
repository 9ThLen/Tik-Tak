"""The beat-window measurement's arms, checks and decision rule.

The GTZAN arm must name the very window the 22,050 Hz floor produced, so that
passing it reproduces the registered rows instead of a neighbouring double; the
rule must keep the phone's window only when it is non-inferior and inside the
usable guard.
"""

from __future__ import annotations

import numpy as np

from eval import beat_window as study


def test_the_gtzan_arm_is_the_floor_a_22050_hz_file_produced():
    # resolveFilter: max(0.05, 1.5 * hop/rate / (60/centre)), hop 512, centre 150.
    assert study.GTZAN_WINDOW == 1.5 * (512 / 22050) / (60 / 150)
    assert abs(study.GTZAN_WINDOW - 0.0871) < 1e-4
    assert study.ARMS["gtzan"] == {"--live-beat-window": study.GTZAN_WINDOW}
    assert study.EXPECTED_WINDOW == {"gtzan": study.GTZAN_WINDOW, "phone": 0.05}


def _block(shift: float, usable_gap: float, n: int = 400, spread: float = 0.002) -> dict:
    rng = np.random.default_rng(0)
    names = [f"x{i}" for i in range(n)]
    gtzan = {name: 0.7 for name in names}
    phone = {name: 0.7 + shift + spread * rng.standard_normal() for name in names}
    return {"noninferiority": study.noninferior(phone, gtzan),
            "usable": {"gtzan": 0.6, "phone": 0.6 + usable_gap}}


def test_a_tie_keeps_the_phone_window():
    assert study.decide(_block(0.0, 0.0))["keep_phone_window"]


def test_a_loss_past_the_margin_pins_the_gtzan_window():
    decision = study.decide(_block(-0.02, 0.0))
    assert not decision["noninferior"] and not decision["keep_phone_window"]


def test_the_usable_guard_overrules_a_tie_in_f():
    decision = study.decide(_block(0.0, -0.03))
    assert decision["noninferior"] and not decision["keep_phone_window"]


def test_the_window_check_reads_what_ran_not_what_was_asked():
    rows = {"gtzan": [{"live_beat_window": study.GTZAN_WINDOW}] * 3,
            "phone": [{"live_beat_window": 0.05}, {"live_beat_window": study.GTZAN_WINDOW}]}
    check = study.window_check(rows)
    assert check["gtzan"]["as_registered"]
    assert not check["phone"]["as_registered"]


def test_reproduction_compares_scores_by_excerpt_and_seed():
    registered = [{"name": "a", "seed": 1, **{k: 0.5 for k in study.SCORED}},
                  {"name": "a", "seed": 2, **{k: 0.6 for k in study.SCORED}}]
    same = [dict(r) for r in reversed(registered)]
    assert study.reproduces(same, registered)["differing"] == 0
    moved = [dict(registered[0], f_measure=0.51), dict(registered[1])]
    assert study.reproduces(moved, registered) == {"rows": 2, "differing": 1, "first": ["a"]}
