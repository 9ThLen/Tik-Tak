# Beat This! Live, a sliding window, or both, in front of LiveTracker — registered 2026-12-07

## Question

Three live front ends, each feeding the same `LiveTracker` and each given
tracker parameters tuned for it on the same development set by the same
procedure: which gives the better beat grid on held-out clean GTZAN? The room
takes are reported beside it, as exploration.

The answer picks what gets integrated into the core. It does not license a
product default: that needs the device measurement and a fresh room session.

## What was known before registering

- The 2026-12-06 exploratory bench (ChatGPT, through LiveTracker and
  LiveMetronome at core `75fcde7`): Beat This! Live clicks F1 67.7% on GTZAN
  against BeatNet's 50.1%, room +28.1 points over BeatNet. No windowed arm.
- P1-B0: offline `final0` through the same tracker leads BeatNet by 0.27–0.42
  in the room.
- The accepted parity at `525c340`: the Beat This! Live step equals the
  whole-file pass; onnxruntime, one i5-9300H core: 6.1 ms per 20 ms frame.
- A three-case smoke test of this harness (`blues.00000`, `blues.00010`, one
  room take) with untuned parameters and a looser tempo rule, run to check the
  plumbing. Nothing else from the windowed arm has been seen.

## Systems

All replay through `tools/eval/dump_analysis --live-activation
--activation-times --activation-emit --activation-model-timing`, so each
frame's value, timestamp and release block are handed over, not modelled by the
binary. Log-mel: `research.eval.beat_this_onnx.log_mel_spectrogram` after
resampling to 22,050 Hz. Code: `research/eval/live_vs_window.py`.

- **live** — `beat_this_live` (manifest pin). Whole-file logits from
  `models/beat_this_live_stream.py` (equal to the stream by the accepted
  parity), sigmoid. Frame *i* is observed at (*i* + 1)/50 s, its label shift,
  and released at *i*/50 + 512/22050 + *R* + 0.0061 s, where *R* = 0.020 s for
  audio not recorded at 22,050 Hz and 0 otherwise.
- **window** — `beat_this_small` (small0) offline on a sliding window, released
  by `research/eval/window_schedule.py`: first pass at 2 s, window *W*, a pass
  every *h*, the newest *E* frames withheld, each frame delivered once, a pass
  applied at its start plus *C(W)*. The mel slice is zero-padded by six frames
  each side. *C(W)* is the 95th percentile of small0 in onnxruntime on one core,
  measured 2026-12-07: 0.11, 0.15, 0.21, 0.29 s for *W* = 4, 6, 8, 10 s.
  Candidates: (*W*, *h*) ∈ {(4, 0.5), (6, 0.5), (8, 0.5), (6, 1.0), (10, 1.0)},
  *E* ∈ {6, 12} — every pair with *C* ≤ *h*/2, at most half of one core.
- **both** — live's observations and release, plus the window's opinion of the
  octave. Each pass of the chosen window configuration yields a tempo: peaks
  are frames with probability > 0.5 that are maxima within ±3 frames, among the
  pass's frames except the newest *E*; the tempo is 60 / median interval, kept
  only with at least six peaks and at least half the intervals within 10% of
  the median. From the pass's release to the next pass's release,
  `--live-anchor-veto` moves the tracker's anchor BPM to the octave of its own
  measurement nearest that tempo (`octaveNearest`); it never replaces the
  measurement. Uses window's chosen (*W*, *h*, *E*).
- **beatnet** — the shipped path, `beatnet_model_1`, shipped parameters. A
  reference, not a contender, and not tuned.

## Data

From `research/eval/live_vs_window_splits.json`, committed with this
registration and written by the script's `splits` command:

- **Dev**: GTZAN excerpts numbered 0 mod 10 — 100.
- **Holdout**: per genre the first 20, by SHA-256 of
  `tiktak/live-vs-window/holdout/2026-12-07:` + name, among eligible excerpts
  outside Dev and the 20 P1-B0 excerpts — 200.
- **Room**: the aligned P1-B0 takes, 79 room and 40 loopback, of 20 excerpts.
  The 2026-12-06 bench has seen them, so here they are exploratory.
- Eligible: readable audio of at least 10 s and at least 8 annotated beats.
  `jazz.00054` fails and is excluded.
- GTZAN is the test set of Beat This!, small0 and Beat This! Live alike, so no
  arm has seen these excerpts in training. GTZAN's known duplicates are not
  removed; the holdout's independence from Dev rests on names alone.

## Tuning, on Dev only

1. Window configuration, with shipped tracker parameters: the candidate with
   the highest mean F (ties: usable rate).
2. Per system, coordinate descent from the shipped values, in this order and
   over these values, at most two passes, stopping early when a pass changes
   nothing: onset exponent {1, 2, 3}; observation gain {4.5, 9, 18}; prior
   rate {0.4, 0.8, 1.6}; prior centre {120, 150}; anchor width {0.02, 0.05,
   0.10}. The onset exponent stops at 3 because above that the
   `LiveMetronome` click-stability test fails.
3. Every configuration: 100 Dev excerpts × RNG seeds {1, 2, 3}. Objective:
   mean F (mir_eval, beats after 5 s, ±70 ms), seeds averaged within excerpt
   first. Ties: usable rate, then fewer parameters changed from shipped.

## Evaluation, frozen

Holdout and room, seeds {1, 2, 3}, averaged within excerpt (room: within song,
over its takes and seeds).

**Primary**: mean F, three contrasts — live − window, live − both,
window − both — each a paired percentile bootstrap over excerpts, 10,000
resamples, seed 20261207, two-sided p = 2 · min(share ≤ 0, share ≥ 0), Holm at
0.05 across the three.

**Secondary**, descriptive with intervals: usable rate (and its contrasts),
median time of the first beat, the gain of each system's tuned parameters over
its shipped ones on Holdout, failed runs, and the release delay of each system.

## Decision rule

- A system is **better** if it has the highest mean F and both of its
  contrasts are positive and Holm-significant.
- If the leader's contrast with the runner-up is not significant, the simpler
  one is chosen, in the order live, both, window: lower latency first, then
  fewer models on the device.
- The room can raise a flag — a reversal is reported and argued — but it does
  not overturn the Holdout result, having been seen before.

## What this cannot see

The phone's cost; a real streaming mel and resampler; anything that happens
after thirty seconds (drift, coasting, episodes of the wrong level); the click
coming back through the microphone; what the tracker does when the music stops.
