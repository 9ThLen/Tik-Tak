"""When each frame of a windowed front end reaches the tracker.

A non-causal model run on a sliding window does not hand the tracker a frame
when the frame happens. It re-reads the last `W` seconds once every `h`, throws
away the newest `E` frames, and delivers what is new some time after the pass
started. This module turns those numbers into the one thing `dump_analysis`
needs to replay that: for each delivered frame, the 512-sample block that
releases it (`--activation-emit`).

It is a pure function on purpose. Nothing here runs a model or the tracker, so
the schedule can be tested exhaustively, and a zero-delay arm and a delayed arm
can replay the *same* activation and differ in this file alone.

## The rules, each of which is a registered part of the design

* **The schedule is on the audio clock.** Pass `k` starts at
  `T_k = W_min + k * h`. Its result is applied at `T_k + C`, never "when the
  inference happened to finish" — that would make the replay depend on the
  machine.
* **What a pass can see.** A frame stamped `t` needs audio up to
  `t + frontend_future` before it exists, so the newest frame pass `k` holds is
  the last one with `t + frontend_future <= T_k`. The window is the newest
  `W * fps` frames; while fewer exist it is all of them, which is the
  growing-prefix cold start.
* **Each frame is delivered once**, from the first pass that covers it with at
  least `E` frames of future. Overlapping windows do not re-deliver.
* **A dropped pass delivers nothing** and the next one re-covers its frames —
  if they are still inside the window. If they are not, they are lost, and the
  loss is reported as a `Gap` rather than papered over: the filter re-randomises
  its phases across a timestamp gap of more than a second, and that is what the
  product would do too.
* **Frames that would be released after the audio ends are not delivered.** The
  harness stops with the samples, and so does a metronome.

## What `dump_analysis` does with an emit value

The model-timing loop advances `now` by one block, increments a one-based block
counter, and then releases every frame whose emit value is at or below it. A
frame available at time `T` is therefore released by block `ceil(T * rate /
512)`, and release is sequential — a frame cannot overtake the one before it.
That is why skipped frames are *absent* from a `Delivery` instead of carrying a
sentinel: a sentinel in the middle would hold back everything after it. The
caller writes the delivered frames' values, their timestamps
(`--activation-times`) and their blocks, three files of equal length.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from fractions import Fraction

__all__ = [
    "BLOCK",
    "Delivery",
    "Gap",
    "WindowSchedule",
    "build",
    "placebo",
    "zero_delay",
]

# The live loop's block, in samples: `kLiveBlock` in tools/eval/dump_analysis.cpp.
BLOCK = 512

# Half the log-mel window at the model's rate. A frame is centred on its
# timestamp, so it cannot be computed until this much audio past it has
# arrived. A streaming resampler's delay is added by the caller.
MEL_HALF_WINDOW_SEC = Fraction(512, 22050)

Number = float | int | Fraction


def _exact(value: Number) -> Fraction:
    """A decimal-exact rational.

    `Fraction(0.1)` is the binary float, a hair above a tenth, and a schedule
    built on it puts a frame on the wrong side of a pass boundary once in a
    while. `Fraction("0.1")` is a tenth.
    """
    if isinstance(value, Fraction):
        return value
    if isinstance(value, bool):
        raise TypeError("a schedule quantity cannot be a bool")
    if isinstance(value, int):
        return Fraction(value)
    if not math.isfinite(value):
        raise ValueError(f"not a finite number: {value!r}")
    return Fraction(repr(float(value)))


@dataclass(frozen=True)
class WindowSchedule:
    """How a windowed front end is run. Times are in seconds of audio."""

    # W: the model re-reads this much, once the stream is that long.
    window_sec: Number
    # h: one pass every this often.
    hop_sec: Number
    # E: newest frames withheld. The model's own authors discard six.
    edge_frames: int
    # C: a pass started at T is applied at T + C. A deadline, not a duration.
    processing_sec: Number
    # W_min: when the first pass runs. None means it waits for a full window.
    first_window_sec: Number | None = None
    # Audio a frame needs past its own timestamp before it exists.
    frontend_future_sec: Number = MEL_HALF_WINDOW_SEC
    # At most this many frames released per block. None is one burst per pass.
    max_frames_per_block: int | None = None
    # Passes whose result arrived after the deadline and was discarded.
    dropped_passes: frozenset[int] = field(default_factory=frozenset)
    # Activation frames per second.
    fps: Number = 50

    def __post_init__(self) -> None:
        window = _exact(self.window_sec)
        hop = _exact(self.hop_sec)
        first = window if self.first_window_sec is None else _exact(self.first_window_sec)
        fps = _exact(self.fps)
        if fps <= 0:
            raise ValueError("fps must be positive")
        if window <= 0 or hop <= 0:
            raise ValueError("window and hop must be positive")
        if (window * fps).denominator != 1:
            raise ValueError("the window must be a whole number of frames")
        if not 0 < first <= window:
            raise ValueError("the first window must be in (0, window]")
        if isinstance(self.edge_frames, bool) or not isinstance(self.edge_frames, int):
            raise TypeError("edge_frames must be an int")
        if not 0 <= self.edge_frames < int(window * fps):
            raise ValueError("edge_frames must be in [0, window frames)")
        if _exact(self.processing_sec) < 0:
            raise ValueError("processing_sec cannot be negative")
        if _exact(self.frontend_future_sec) < 0:
            raise ValueError("frontend_future_sec cannot be negative")
        if self.max_frames_per_block is not None and self.max_frames_per_block < 1:
            raise ValueError("max_frames_per_block must be at least 1")
        if any((not isinstance(k, int)) or k < 0 for k in self.dropped_passes):
            raise ValueError("dropped passes are non-negative pass indices")

    @property
    def window_frames(self) -> int:
        return int(_exact(self.window_sec) * _exact(self.fps))

    def pass_time(self, index: int) -> Fraction:
        """T_k, the audio time pass `index` starts at."""
        first = self.window_sec if self.first_window_sec is None else self.first_window_sec
        return _exact(first) + index * _exact(self.hop_sec)

    def newest_frame(self, index: int) -> int:
        """The last frame pass `index` holds; -1 if it holds none."""
        seen = (self.pass_time(index) - _exact(self.frontend_future_sec)) * _exact(self.fps)
        return math.floor(seen)

    def max_consecutive_drops(self) -> int:
        """How many passes in a row may be lost without losing a frame.

        After `m` drops the next pass must still reach back to the first frame
        the dropped ones would have delivered, which needs
        `W >= (m + 1) * h + E / fps`.
        """
        reach = _exact(self.window_sec) - self.edge_frames / _exact(self.fps)
        return max(0, math.floor(reach / _exact(self.hop_sec)) - 1)


@dataclass(frozen=True)
class Gap:
    """Frames no pass could deliver, because they had left the window."""

    first_frame: int
    last_frame: int
    pass_index: int  # the pass that found them gone

    @property
    def frames(self) -> int:
        return self.last_frame - self.first_frame + 1


@dataclass(frozen=True)
class Delivery:
    """Which frames reach the tracker, and in which block each is released."""

    # Activation-frame indices, strictly increasing. Frame n is stamped n / fps.
    frames: tuple[int, ...]
    # One-based block that releases each; non-decreasing.
    emit: tuple[int, ...]
    # The pass each came from; -1 where no pass is involved (zero delay).
    passes: tuple[int, ...]
    # How many frames past itself the model had seen when it decided each.
    future_frames: tuple[int, ...]
    gaps: tuple[Gap, ...]
    # Passes that ran and were discarded.
    dropped: tuple[int, ...]
    # Frames a pass produced whose release fell after the audio ended.
    tail_frames: int
    total_frames: int
    total_blocks: int
    rate: int
    fps: Fraction

    def times(self) -> list[float]:
        """Observation timestamps, as one division each.

        `n * 0.02` drifts from `n / 50` in the last bits, and the filter
        integrates over the gaps between observations, so the replay must use
        the same expression the activation was produced with.
        """
        return [float(Fraction(n) / self.fps) for n in self.frames]

    def release_sec(self) -> list[float]:
        """Audio time at the end of each frame's releasing block."""
        return [block * BLOCK / self.rate for block in self.emit]

    def delay_sec(self) -> list[float]:
        """How long after its own timestamp each frame is released."""
        return [release - stamp
                for release, stamp in zip(self.release_sec(), self.times())]

    def lookahead_frames(self) -> tuple[int, int]:
        """Least and most future any delivered frame was decided with."""
        if not self.future_frames:
            return (0, 0)
        return (min(self.future_frames), max(self.future_frames))


def _blocks(samples: int) -> int:
    return -(-samples // BLOCK)


def _release_block(time_sec: Fraction, rate: int) -> int:
    """The first block whose end is at or after `time_sec`. Blocks are one-based."""
    return max(1, math.ceil(time_sec * rate / BLOCK))


def _check_stream(total_frames: int, samples: int, rate: int) -> None:
    if isinstance(rate, bool) or not isinstance(rate, int) or rate <= 0:
        raise ValueError("the sample rate must be a positive integer")
    if total_frames < 0 or samples < 0:
        raise ValueError("frame and sample counts cannot be negative")


def build(total_frames: int, samples: int, rate: int,
          schedule: WindowSchedule) -> Delivery:
    """The delivery a windowed front end gives a stream of `samples` at `rate`.

    `total_frames` is the length of the activation the frames are taken from;
    a pass never delivers a frame the activation does not have.
    """
    _check_stream(total_frames, samples, rate)
    fps = _exact(schedule.fps)
    duration = Fraction(samples, rate)
    total_blocks = _blocks(samples)
    processing = _exact(schedule.processing_sec)
    cap = schedule.max_frames_per_block

    frames: list[int] = []
    emit: list[int] = []
    passes: list[int] = []
    future: list[int] = []
    gaps: list[Gap] = []
    dropped: list[int] = []
    tail = 0

    delivered_up_to = -1   # the watermark: last frame handed over or lost
    block = 0              # block of the last released frame
    in_block = 0           # frames already released in it

    index = 0
    while schedule.pass_time(index) <= duration:
        start = schedule.pass_time(index)
        newest = min(schedule.newest_frame(index), total_frames - 1)
        top = newest - schedule.edge_frames
        oldest = max(0, newest - schedule.window_frames + 1)

        if index in schedule.dropped_passes:
            dropped.append(index)
            index += 1
            continue

        first = delivered_up_to + 1
        if top >= first:
            if oldest > first:
                gaps.append(Gap(first, oldest - 1, index))
                first = oldest
            release = _release_block(start + processing, rate)
            for frame in range(first, top + 1):
                target = max(release, block)
                if cap is not None and target == block and in_block >= cap:
                    target = block + 1
                if target != block:
                    block, in_block = target, 0
                in_block += 1
                if block > total_blocks:
                    tail += 1
                    continue
                frames.append(frame)
                emit.append(block)
                passes.append(index)
                future.append(newest - frame)
            delivered_up_to = top
        index += 1

    return Delivery(frames=tuple(frames), emit=tuple(emit), passes=tuple(passes),
                    future_frames=tuple(future), gaps=tuple(gaps),
                    dropped=tuple(dropped), tail_frames=tail,
                    total_frames=total_frames, total_blocks=total_blocks,
                    rate=rate, fps=fps)


def zero_delay(delivery: Delivery) -> Delivery:
    """The same frames, each released in the block its own timestamp falls in.

    This is the decomposition arm: identical activation bytes, identical frame
    set, no lateness. It is not a causal system — every frame was still decided
    with `future_frames` of audio it could not have had by then — and a column
    built from it must carry `lookahead_frames()` beside it.
    """
    emit = tuple(
        min(delivery.total_blocks,
            _release_block(Fraction(frame) / delivery.fps, delivery.rate))
        for frame in delivery.frames)
    return Delivery(frames=delivery.frames, emit=emit,
                    passes=tuple(-1 for _ in delivery.frames),
                    future_frames=delivery.future_frames, gaps=delivery.gaps,
                    dropped=delivery.dropped, tail_frames=delivery.tail_frames,
                    total_frames=delivery.total_frames,
                    total_blocks=delivery.total_blocks, rate=delivery.rate,
                    fps=delivery.fps)


def placebo(delivery: Delivery, blocks: int = 1) -> Delivery:
    """The same delivery, every release moved by `blocks`.

    The tracker is deterministic but not smooth: releasing identical
    observations a block later is already a different run. The paired
    difference between a delivery and its placebo is the floor under which a
    "cost of delay" is not a finding.
    """
    emit = tuple(min(delivery.total_blocks, max(1, block + blocks))
                 for block in delivery.emit)
    return Delivery(frames=delivery.frames, emit=emit, passes=delivery.passes,
                    future_frames=delivery.future_frames, gaps=delivery.gaps,
                    dropped=delivery.dropped, tail_frames=delivery.tail_frames,
                    total_frames=delivery.total_frames,
                    total_blocks=delivery.total_blocks, rate=delivery.rate,
                    fps=delivery.fps)
