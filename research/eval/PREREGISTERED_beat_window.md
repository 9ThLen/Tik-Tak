# The beat window Beat This! Live's tracker runs with — registered 2026-12-10

## Question

Does Beat This! Live at four frames a call lose accuracy on clean GTZAN when
its tracker uses the phone's beat window (0.05 of a period) instead of the
window every GTZAN number was measured with (0.087)?

The answer decides one of two things. Either the phone keeps the window it
runs now, and the GTZAN numbers carry over to it. Or the GTZAN window is pinned
for an observation-fed Beat This! Live, so the phone runs what was measured.
It does not tune the window: no other value is tried.

## What was known before registering

- `LiveTracker::resolveFilter` sets the window to
  max(0.05, 1.5 · hop / rate / (60 / prior centre)). The hop is the live ODF's,
  and it counts even for a tracker fed through `observe()`, which never runs
  that ODF.
- `dump_analysis` hands the live tracker the analysis ODF, with a 512-sample
  hop at the file's rate. Live's frozen prior centre is 150 BPM.
  - On a 22,050 Hz GTZAN file the window is therefore 1.5 · 23.2 ms / 0.4 s =
    **0.0871**. Every GTZAN figure for Beat This! Live ran at it: the three-way
    comparison, Live-vs-Zero on Fresh and Holdout, and the core path at four
    frames.
  - On the P1-B0 takes, all 119 recorded at 48 kHz, the floor is 0.040, so the
    window stays at **0.05**.
- The C API (`tt_live_create_for_beat_this_live`) configures the tracker with
  `liveConfigFor(rate)`, whose hop is about 10.7 ms at any rate. The phone
  therefore runs at **0.05**.
- No run has compared the two windows. A smoke test of this harness ran
  `blues.00001` and one room take under seed 1 only. Each arm reproduced the
  registered row where its window is the one that ran there. Those two rows are
  all that has been seen.

## Arms

Both arms replay the live_k4 stream exactly as the Live-vs-Zero study did: the
same cached logits, the same release schedule and the same frozen Live
parameters (`tune_live.json`: onset exponent 3, observation gain 18, prior
rate 1.6, prior centre 150, anchor width 0.02). The binary is `dump_analysis`
built from this commit. Code: `research/eval/beat_window.py`.

| arm | flag | window it runs with |
|---|---|---|
| **gtzan** | `--live-beat-window 0.08707482993197278` | 0.0871 at both rates |
| **phone** | `--live-capture-config 1`, the C API's tracker configuration | 0.05 at both rates |

The gtzan arm's value is the 22,050 Hz floor, computed with the same
operations, so on GTZAN it equals the registered run's window to the last bit.

## Data

| set | excerpts | role |
|---|---|---|
| **Fresh** | 679 | **primary** |
| **Holdout** | 200 | secondary |
| **Room** | 79 room and 40 loopback takes, 20 songs | exploratory |

These are the Live-vs-Zero study's splits, unchanged. Every set has been seen at
0.087 on GTZAN and at 0.05 in the room, for live_k4 among other arms. Seeds are
{1, 2, 3}. F is averaged within an excerpt, and in the room within a song over
its takes and seeds.

## Checks that make a run valid

1. Each row records the window `dump_analysis` reports it ran with. Each arm
   must show exactly its registered window on every row of every split.
2. On Fresh and Holdout the gtzan arm must reproduce the registered live_k4
   rows bit for bit. In the room the phone arm must.

A run that fails either check is not read. The cause is reported instead.

## Primary endpoint and rule, on Fresh

Δ = mean F(phone) − mean F(gtzan), paired by excerpt.

- **Test:** non-inferiority with a margin of 0.01, by a paired bootstrap (the
  studies' seed, 10,000 resamples). It is one-sided at α = 0.025, with a single
  test and no correction.
- **Usable guard:** the phone's usable rate may be at most 2 points below the
  gtzan arm's, as a point estimate.
- **Keep 0.05** if the phone is non-inferior and inside the guard. Nothing
  changes in the core, and the GTZAN numbers are quoted for the phone with the
  measured Δ beside them.
- **Otherwise, pin the GTZAN window** for an observation-fed Beat This! Live.
  That window is the one it was tuned and evaluated at. The change itself is
  left to the owner.

The margin is half of Live-vs-Zero's, because this is one parameter of one arm
rather than a choice of model.

## Secondary and exploratory, reported and not decisive

- **Holdout:** the same contrast, with its CI.
- **Room and loopback:** the same contrast, by song, with 20 songs. This is the
  only place the phone's conditions are approached. Suppose its CI excludes
  zero in the direction that contradicts the Fresh decision. Then that
  disagreement is put to the owner rather than resolved here.

## What this does not model

- It is the bench, not the phone. There is no device, no device timing, and
  no capture chain other than the P1-B0 takes.
- It covers one stream (live_k4) and one set of tracker parameters. Whether
  0.05 would want different parameters is not asked.
- `--live-capture-config` also changes the evidence half-width that click
  gating and the octave press use. Neither runs in a replay, so the arms differ
  in the beat window alone.
