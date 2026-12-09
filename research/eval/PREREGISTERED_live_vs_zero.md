# Beat This! Live or Live Zero, a frame or a chunk at a time, in front of LiveTracker — registered 2026-12-09

## Question

Six arms, {Live, Zero} × {1, 2, 4} frames per network call, each feeding the
same `LiveTracker`: which is the cheapest per frame without being worse than
Live at one frame per call, the winner of the three-way comparison, on clean
GTZAN that no arm has seen?

The answer picks the model and the chunk the phone measurement starts from. It
does not license a product default: that needs the phone and a fresh room
session. It does not rank the arms by accuracy either.

## What was known before registering

- **The three-way comparison** (`PREREGISTERED_live_vs_window.md`, run at
  `29c5dc9`). Live, with its tuned tracker (observation gain 18, prior rate
  1.6, the rest shipped), scored mean F 0.792 and usable 58.7% on the 200
  Holdout excerpts. The window scored 0.783, both together 0.773, BeatNet
  0.687, and Live in the room 0.725. Those Holdout excerpts have therefore been
  seen, for Live at one frame per call with a 6.1 ms cost.
- **The 2026-12-06 exploratory bench** (ChatGPT, untuned tracker with
  BeatNet's parameters, its own scoring):

  | | Zero | Live |
  |---|---|---|
  | GTZAN F1 | 66.5% | 67.7% |
  | iPhone room F1 | 58.0% | 60.8% |
  | loopback F1 | 67.8% | 72.4% |
  | room at −12 dB F1 | 57.6% | 54.5% |

  That bench had no chunked arm.
- **The mobile preflight at `36d7c0c`.**
  - Live costs 12.3 M MACs per frame and Zero 10.3 M; both have 2.10 M
    parameters. Their states are 15.8 MB and 7.9 MB.
  - Neither NNAPI nor CoreML can take the graph: it splits into 65–83
    partitions. The unsupported ops are the rotary sin/cos, Erf, the comparisons
    that build the position mask, ReduceL2 and Expand. The phone will run it on
    the CPU.
- **The cost measurement at `bbb2e6b`** (table below). A call takes nearly the
  same time whether it carries one, two or four frames: Live's median is
  7.3–7.8 ms at all three. So the cost per frame falls almost in proportion to
  the chunk.
- No Zero arm and no chunked arm has been run through this harness on any
  split. The harness's tests run on synthetic data.

## Arms

Each arm replays through `tools/eval/dump_analysis --live-activation
--activation-times --activation-emit --activation-model-timing`, with the
binary of the three-way comparison. Code: `research/eval/live_vs_zero.py`.

- **Values.** The sigmoid of the whole-file beat logits of the model's
  manifest-pinned checkpoint, computed through `models/beat_this_live_stream.py`.
  The accepted parity at `525c340` shows this equals the stream at any chunk.
- **Timestamp.** Frame *i* is the evidence for (*i* + *s*)/50 s, where *s* is
  the checkpoint's label shift: 1 for Live, 3 for Zero.
- **Release.** A chunk's frames are released together, at the first
  512-sample block boundary after (*last*)/50 + 512/22050 + *R* + *C*(model,
  *k*).
  - *last* is the chunk's last frame.
  - *R* = 0.020 s for audio not recorded at 22,050 Hz, and 0 otherwise.
  - A final partial chunk is released when its own last frame arrives.
- **Cost.** *C* is the p95 time per call measured by `live_vs_zero.py cost`:
  onnxruntime 1.28 with one thread, two state sets bound through IoBinding and
  swapped after each call (as `BeatThisLiveSession` does), i5-9300H, the median
  of three runs over `blues.00000`.

| arm | *C* per call | per frame |
|---|---|---|
| live_k1 | 9.6 ms | 9.6 ms |
| live_k2 | 9.6 ms | 4.8 ms |
| live_k4 | 8.1 ms | 2.0 ms |
| zero_k1 | 5.0 ms | 5.0 ms |
| zero_k2 | 4.8 ms | 2.4 ms |
| zero_k4 | 6.8 ms | 1.7 ms |

At chunk 1 this is exactly the three-way comparison's live release; a test
holds it bit for bit. live_k1 here differs from that study's live only in
*C*: 9.6 ms p95 against a 6.1 ms median. It is reported beside 0.792 but is not
expected to equal it.

## Data

| set | excerpts | role |
|---|---|---|
| **Dev** | 100 (GTZAN numbers divisible by 10) | tuning Zero, as before |
| **Fresh** | 679 | **primary** |
| **Holdout** | 200 | secondary; already seen for live_k1 |
| **Room** | 79 room and 40 loopback takes | exploratory |

- **Fresh** is every GTZAN excerpt outside the three-way comparison's Dev,
  Holdout, 20 P1-B0 excerpts and its one exclusion. It is committed as
  `research/eval/live_vs_zero_splits.json`.
- **Room** is the aligned P1-B0 takes. The 2026-12-06 bench has seen them for
  both models.
- GTZAN is the test set of both checkpoints, so no arm has trained on it.
- GTZAN's known duplicates are not removed. Fresh's independence from Dev rests
  on names alone.

## Tuning, on Dev only

- **Live** is frozen from the three-way comparison's `tune_live.json`; it is not
  tuned again.
- **Zero** is tuned by that comparison's procedure exactly, at chunk 1 with its
  own *C*:
  - coordinate descent from the shipped values over the same grid (onset
    exponent, observation gain, prior rate, prior centre, anchor width), at
    most two passes;
  - Dev × seeds {1, 2, 3};
  - objective mean F; ties go to usable rate, then to fewer parameters changed.
- **Chunked arms** use their model's chunk-1 parameters.

## Evaluation, frozen

Fresh, Holdout and the room are each run under seeds {1, 2, 3} and averaged
within an excerpt (the room within a song, over its takes and seeds).

**Primary, on Fresh.** Each of the five arms *A* is tested for non-inferiority
to live_k1 in mean F, with a margin of 0.02:

- a paired bootstrap over excerpts of mean(F_A − F_live_k1), 10,000 resamples,
  seed 20261207;
- p = the share of resampled means ≤ −0.02;
- Holm across the five at one-sided α = 0.025.

An arm is non-inferior if Holm-significant.

The margin of 0.02 F is about two thirds of what tuning the tracker gained Live
(+0.032 on Holdout), and about the half-width of the live − window interval.
It is the largest loss this study accepts in exchange for a frame that costs
two to six times less.

**Secondary, descriptive with intervals:**

- usable rate and its contrasts;
- two-sided paired contrasts of F;
- median time of the first beat;
- Zero's tuning gain, zero_k1 against Zero with shipped parameters;
- failed runs;
- cost per frame;
- all of the above on Holdout and in the room.

## Decision rule

- **Eligible:** live_k1, and every non-inferior arm whose usable rate on Fresh
  is no more than 0.05 below live_k1's.
- **Chosen:** the eligible arm with the lowest cost per frame. Ties go in the
  order live_k1, live_k2, live_k4, zero_k1, zero_k2, zero_k4.
- **Flags:** if the chosen arm falls more than 0.02 below live_k1 on Holdout or
  in the room, this is reported and argued. It does not overturn Fresh, because
  those sets were seen before.
- If the phone later shows headroom, the choice can move towards accuracy.
  That is a later decision, not this one.

## What this cannot see

- **The phone:** its cost per call, and whether per-call overhead dominates
  there as it does on this CPU.
- **The mel and the resampler:** their cost is not counted. Their values are
  bit-identical to the whole-signal code by test.
- **The live room:** a live microphone and the click coming back through it.
- **Longer and changing music:** anything after thirty seconds (drift,
  coasting, episodes at the wrong level), and tempo changes. GTZAN rarely
  changes tempo, and that is where a chunk's delay should matter most.
- **How the tracker is polled on a device:** `dump_analysis` asks for a beat
  once per 512-sample block, not once per output buffer.
