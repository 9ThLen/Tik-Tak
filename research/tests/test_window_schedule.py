"""The delivery schedule of a windowed front end, and its seam with the core."""

from __future__ import annotations

import json
import subprocess
from fractions import Fraction

import numpy as np
import pytest

from eval.analysis import DEFAULT_BINARY
from eval.window_schedule import (BLOCK, Delivery, WindowSchedule, build,
                                  placebo, zero_delay)

RATE = 22050
FPS = 50


def stream(seconds: float, rate: int = RATE) -> tuple[int, int]:
    """(activation frames, audio samples) for a recording this long."""
    samples = int(round(seconds * rate))
    return int(seconds * FPS), samples


def schedule(**overrides) -> WindowSchedule:
    values = dict(window_sec=6, hop_sec=1, edge_frames=6, processing_sec=0.3)
    values.update(overrides)
    return WindowSchedule(**values)


def replay(delivery: Delivery, samples: int) -> list[float]:
    """`now` at which the model-timing loop releases each frame.

    A transcription of the loop in tools/eval/dump_analysis.cpp: advance the
    clock by one block, count it, then release every frame whose emit value has
    been reached, in order. Frames still held when the audio ends are not
    released.
    """
    released: list[float] = []
    now = 0.0
    block_index = 0
    next_frame = 0
    for position in range(0, samples, BLOCK):
        take = min(BLOCK, samples - position)
        now += take / delivery.rate
        block_index += 1
        while (next_frame < len(delivery.emit)
               and delivery.emit[next_frame] <= block_index):
            released.append(now)
            next_frame += 1
    return released


def test_every_frame_is_delivered_once_and_in_order() -> None:
    frames, samples = stream(30.0)
    delivery = build(frames, samples, RATE, schedule())

    assert list(delivery.frames) == list(range(len(delivery.frames)))
    assert not delivery.gaps and not delivery.dropped
    assert all(a <= b for a, b in zip(delivery.emit, delivery.emit[1:]))
    assert 1 <= min(delivery.emit) and max(delivery.emit) <= delivery.total_blocks


def test_the_core_loop_releases_exactly_what_the_schedule_says() -> None:
    frames, samples = stream(30.0)
    plan = schedule()
    delivery = build(frames, samples, RATE, plan)
    released = replay(delivery, samples)

    assert len(released) == len(delivery.frames)
    block_sec = BLOCK / RATE
    for now, index in zip(released, delivery.passes):
        due = float(plan.pass_time(index)) + 0.3
        # Not before the deadline, and in the first block that reaches it.
        assert now >= due - 1e-9
        assert now - block_sec < due + 1e-9


def test_nothing_is_released_before_it_could_exist() -> None:
    frames, samples = stream(30.0)
    plan = schedule(edge_frames=10, processing_sec=0.25)
    delivery = build(frames, samples, RATE, plan)

    earliest = float(plan.frontend_future_sec) + 10 / FPS + 0.25
    assert min(delivery.delay_sec()) >= earliest - 1e-9


def test_a_pass_arrives_as_one_burst_of_one_hop() -> None:
    frames, samples = stream(30.0)
    delivery = build(frames, samples, RATE, schedule())

    by_pass: dict[int, set[int]] = {}
    counts: dict[int, int] = {}
    for index, block in zip(delivery.passes, delivery.emit):
        by_pass.setdefault(index, set()).add(block)
        counts[index] = counts.get(index, 0) + 1

    assert all(len(blocks) == 1 for blocks in by_pass.values())
    steady = [counts[index] for index in sorted(counts)[1:]]
    assert steady and set(steady) == {FPS}


def test_the_lookahead_is_a_range_and_the_edge_is_its_floor() -> None:
    frames, samples = stream(30.0)
    delivery = build(frames, samples, RATE, schedule(edge_frames=6))

    steady = [future for future, index in zip(delivery.future_frames, delivery.passes)
              if index > 0]
    assert min(steady) == 6
    assert max(steady) == 6 + FPS - 1
    assert delivery.lookahead_frames()[0] == 6


def test_waiting_for_a_full_window_delays_the_first_frame_by_the_window() -> None:
    frames, samples = stream(30.0)
    full = build(frames, samples, RATE, schedule())
    early = build(frames, samples, RATE, schedule(first_window_sec=2))

    assert full.release_sec()[0] == pytest.approx(6.3, abs=BLOCK / RATE)
    assert early.release_sec()[0] == pytest.approx(2.3, abs=BLOCK / RATE)
    # Both end up delivering the same frames; only when differs.
    assert early.frames[: len(full.frames)] == full.frames[: len(early.frames)]
    first_pass = [frame for frame, index in zip(early.frames, early.passes) if index == 0]
    assert first_pass == list(range(0, 2 * FPS - 2 - 6 + 1))


def test_a_dropped_pass_is_made_up_by_the_next_one() -> None:
    frames, samples = stream(30.0)
    whole = build(frames, samples, RATE, schedule())
    holed = build(frames, samples, RATE, schedule(dropped_passes=frozenset({5})))

    assert holed.dropped == (5,)
    assert not holed.gaps
    assert holed.frames == whole.frames
    assert 5 not in holed.passes
    assert sum(1 for index in holed.passes if index == 6) == 2 * FPS
    # The frames the lost pass owed arrive one hop later than they would have.
    late = [h - w for h, w, index in zip(holed.emit, whole.emit, whole.passes)
            if index == 5]
    assert set(late) == {holed.emit[holed.passes.index(6)]
                         - whole.emit[whole.passes.index(5)]}
    assert late[0] * BLOCK / RATE == pytest.approx(1.0, abs=BLOCK / RATE)


def test_the_window_bounds_how_many_passes_may_be_lost() -> None:
    plan = schedule(window_sec=3)
    # W = 3 s, h = 1 s, E = 6 frames: (m + 1) * 1 + 0.12 <= 3 gives m = 1.
    assert plan.max_consecutive_drops() == 1
    assert schedule(window_sec=6).max_consecutive_drops() == 4
    assert schedule(window_sec=1, first_window_sec=1).max_consecutive_drops() == 0

    frames, samples = stream(30.0)
    one = build(frames, samples, RATE, schedule(window_sec=3,
                                                dropped_passes=frozenset({5})))
    two = build(frames, samples, RATE, schedule(window_sec=3,
                                                dropped_passes=frozenset({5, 6})))
    assert not one.gaps
    assert len(two.gaps) == 1
    # Three hops and the edge to cover, a window of three hops to do it with.
    assert two.gaps[0].frames == 3 * FPS + 6 - 3 * FPS
    assert two.gaps[0].pass_index == 7

    lost = set(range(two.gaps[0].first_frame, two.gaps[0].last_frame + 1))
    assert lost.isdisjoint(two.frames)
    assert set(two.frames) | lost == set(one.frames)


def test_metering_spreads_a_burst_without_reordering_it() -> None:
    frames, samples = stream(30.0)
    burst = build(frames, samples, RATE, schedule())
    metered = build(frames, samples, RATE, schedule(max_frames_per_block=10))

    per_block: dict[int, int] = {}
    for block in metered.emit:
        per_block[block] = per_block.get(block, 0) + 1
    assert max(per_block.values()) <= 10
    assert all(a <= b for a, b in zip(metered.emit, metered.emit[1:]))
    assert all(m >= b for m, b in zip(metered.emit, burst.emit))
    assert metered.frames == burst.frames[: len(metered.frames)]
    assert len(metered.frames) + metered.tail_frames == len(burst.frames) + burst.tail_frames


def test_frames_due_after_the_audio_ends_are_counted_not_delivered() -> None:
    frames, samples = stream(10.0)
    # The pass at T = 10 s is due at 10.3 s, and the audio stops at 10 s.
    delivery = build(frames, samples, RATE, schedule())

    assert delivery.tail_frames == FPS
    assert max(delivery.emit) <= delivery.total_blocks
    assert len(replay(delivery, samples)) == len(delivery.frames)


def test_zero_delay_keeps_the_frames_and_moves_only_the_release() -> None:
    frames, samples = stream(30.0)
    delayed = build(frames, samples, RATE, schedule())
    instant = zero_delay(delayed)

    assert instant.frames == delayed.frames
    assert instant.times() == delayed.times()
    assert instant.future_frames == delayed.future_frames
    for now, stamp in zip(replay(instant, samples), instant.times()):
        assert stamp - 1e-9 <= now < stamp + BLOCK / RATE + 1e-9
    assert max(instant.delay_sec()) < BLOCK / RATE + 1e-9
    assert min(delayed.delay_sec()) > 0.3


def test_a_placebo_moves_every_release_by_one_block() -> None:
    frames, samples = stream(30.0)
    instant = zero_delay(build(frames, samples, RATE, schedule()))
    shifted = placebo(instant)

    assert shifted.frames == instant.frames
    moved = [s - i for s, i in zip(shifted.emit, instant.emit)]
    assert set(moved) <= {0, 1}
    assert moved.count(0) == sum(1 for block in instant.emit
                                 if block == instant.total_blocks)


def test_pass_times_are_exact_for_a_decimal_hop() -> None:
    plan = schedule(hop_sec=0.1, frontend_future_sec=0)
    for index in range(2000):
        assert plan.pass_time(index) == Fraction(60 + index, 10)
        assert plan.newest_frame(index) == (60 + index) * 5


def test_timestamps_are_one_division_each() -> None:
    frames, samples = stream(30.0)
    delivery = build(frames, samples, RATE, schedule())
    assert delivery.times() == [n / FPS for n in delivery.frames]


def test_the_block_grid_follows_the_file_rate() -> None:
    frames, samples = stream(30.0, rate=48_000)
    delivery = build(frames, samples, 48_000, schedule())

    assert delivery.total_blocks == -(-samples // BLOCK)
    assert delivery.release_sec()[0] == pytest.approx(6.3, abs=BLOCK / 48_000)
    assert len(replay(delivery, samples)) == len(delivery.frames)


@pytest.mark.parametrize("overrides", [
    dict(window_sec=0),
    dict(hop_sec=0),
    dict(window_sec=6.01),              # not a whole number of frames
    dict(first_window_sec=7),           # longer than the window
    dict(first_window_sec=0),
    dict(edge_frames=-1),
    dict(edge_frames=300),              # the whole window withheld
    dict(processing_sec=-0.1),
    dict(max_frames_per_block=0),
    dict(dropped_passes=frozenset({-1})),
    dict(fps=0),
])
def test_a_schedule_that_cannot_run_is_refused(overrides) -> None:
    with pytest.raises((ValueError, TypeError)):
        schedule(**overrides)


def test_a_stream_shorter_than_the_first_window_delivers_nothing() -> None:
    frames, samples = stream(4.0)
    delivery = build(frames, samples, RATE, schedule())
    assert delivery.frames == () and delivery.tail_frames == 0


@pytest.mark.skipif(not DEFAULT_BINARY.is_file(), reason="dump_analysis is not built")
@pytest.mark.parametrize("variant", ["delayed", "instant", "metered"])
def test_the_core_consumes_the_schedule_frame_for_frame(tmp_path, variant) -> None:
    """The real loop, not the transcription above, against the same schedule."""
    seconds, rate = 14.0, 48_000
    samples = int(seconds * rate)
    audio = tmp_path / "silence.f32"
    np.zeros(samples, dtype=np.float32).tofile(audio)

    total = int(seconds * FPS)
    values = np.full(total, 0.02)
    values[::25] = 0.9   # a beat every half second

    plan = schedule(first_window_sec=2,
                    max_frames_per_block=8 if variant == "metered" else None)
    delivery = build(total, samples, rate, plan)
    if variant == "instant":
        delivery = zero_delay(delivery)
    assert delivery.frames

    activation = tmp_path / "activation.txt"
    emit = tmp_path / "emit.txt"
    times = tmp_path / "times.txt"
    activation.write_text("\n".join(f"{values[n]:.17g}" for n in delivery.frames))
    emit.write_text("\n".join(str(block) for block in delivery.emit))
    times.write_text("\n".join(f"{t:.17g}" for t in delivery.times()))

    done = subprocess.run(
        [str(DEFAULT_BINARY), str(audio), str(rate),
         "--live-activation", str(activation), "--activation-fps", str(FPS),
         "--live-sample-hz", str(FPS), "--activation-model-timing",
         "--activation-emit", str(emit), "--activation-times", str(times)],
        capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr[:400]
    payload = json.loads(done.stdout)

    # Every frame the schedule lists was observed, and none it withheld.
    assert payload["live_frames"] == len(delivery.frames)
    assert len(delivery.frames) < total
