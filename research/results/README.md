# What is in here, and what each number is allowed to say

Artifacts written by the scripts in `research/eval/`. Every one carries a
`provenance` block: the commit, whether the tree was clean, SHA-256 of the
binary and of each model, and the per-corpus counts. **`tree_clean: false` means
the commit does not identify the binary that produced the number.** Committing
afterwards does not repair that — the run has to be repeated.

Which corpus a number came from decides what it can be used for, and this is not
a formality here:

| corpus | status | what it can answer |
|---|---|---|
| ballroom | in `beatnet_model_1`'s training set | nothing about performance |
| GTZAN | out of fold 1's training, in folds 2 and 3's | fold 1 only |
| SMC | out of all three | anything, but at 3.2% usable it has no resolution |
| RWC | out of all three — **development corpus since 2026-08-03** | debugging, factorization, regression; not confirmation |
| Harmonix | out of all three — **spent 2026-08-04** on the pre-registered ensemble test | that one hypothesis, honestly; a development corpus from now on |

RWC became a development corpus the moment `anchor_width_octaves` was chosen by
looking at it and the averaged activation was taken seriously after seeing its
scores. It is still the most useful corpus here for finding out *why* something
fails. It can no longer say that a chosen configuration is good.

**An averaged activation narrows that table further, and permanently.** The row
for GTZAN says "fold 1 only" for a reason: folds 2 and 3 were trained on GTZAN,
and folds 1 and 3 on Ballroom. So a mean of the three is train-on-test on both,
and the shipped single fold may be quoted on GTZAN where the ensemble may not —
they are not comparable there at all. Adopting `EnsembleMean` retires 1,697 of
the 2,760 annotated recordings here as evaluation ground, leaving Harmonix,
RWC and SMC. That is a cost of the ensemble, not merely of testing it, and it is
the strongest argument for recording new material.

## Beat This! Live at four frames a call: Zero ties on clean audio and loses the room

`live_vs_zero/` holds the registered comparison of
`eval/PREREGISTERED_live_vs_zero.md`. It runs Beat This! Live and Live Zero at
one, two and four frames per network call, each through the same `LiveTracker`
replay.

* **Build:** clean tree at `1355328`. The per-run rows (10 MB) are not
  committed; `evaluate_summary.json` keeps every summary and interval.
* **Data:** GTZAN is the test set of both checkpoints.
* **Cost** (`cost.json`: onnxruntime, one i5-9300H core, p95 per call). A call
  costs nearly the same at one frame as at four, so the cost per frame falls
  with the chunk: 9.6, 4.8 and 2.0 ms for Live, 5.0, 2.4 and 1.7 ms for Zero.
* **Phone accelerators** (`preflight_*.json`). Neither NNAPI nor CoreML takes
  the step graph (65–83 partitions), so a phone runs it on the CPU. Live costs
  12.3 M MACs a frame, Zero 10.3 M.

**Primary:** 679 GTZAN excerpts that no earlier split had used. Mean F, with the
difference from `live_k1` and its 95% interval:

| arm | ms a frame | F | − live_k1 | usable |
|---|---:|---:|---|---:|
| live_k1 | 9.6 | 0.772 | — | 58.5% |
| live_k2 | 4.8 | 0.767 | −0.005 [−0.006, −0.003] | 57.7% |
| live_k4 | 2.0 | 0.764 | −0.008 [−0.010, −0.006] | 58.3% |
| zero_k1 | 5.0 | 0.776 | +0.004 [−0.003, +0.012] | 59.9% |
| zero_k2 | 2.4 | 0.773 | +0.002 [−0.006, +0.009] | 59.5% |
| zero_k4 | 1.7 | 0.767 | −0.004 [−0.012, +0.003] | 59.2% |

All five arms are non-inferior at the registered margin of 0.02. The rule picks
the cheapest, `zero_k4`. The 200 Holdout excerpts agree. Tuning the tracker for
Zero (`tune_zero.json`: gain 18, prior rate 1.6, prior centre 120) was worth
+0.030.

**The room raised the flag the registration provides for.** These are the
P1-B0 takes of 20 songs, seen before, so this is exploratory:

| | room | loopback |
|---|---|---|
| zero_k1 − live_k1 | −0.111 [−0.181, −0.040] | −0.030 [−0.069, +0.004] |
| zero_k4 − live_k1 | −0.120 [−0.191, −0.046] | −0.041 [−0.082, −0.005] |
| live_k4 − live_k1 | −0.001 [−0.002, +0.002] | +0.004 [−0.003, +0.013] |

* **It is not a tuning artefact.** With the shipped tracker parameters for
  both models, Zero is still −0.108 in the room.
* **The room widens the gap.** Zero minus Live in the room, less the same in
  the loopback, is −0.081 [−0.155, −0.005].
* **It is not reconciled with the exploratory bench.** That bench of
  2026-12-06 saw only −2.8 points for Zero in the room, scored by click F1
  with an untuned tracker.

**Decision (owner, 2026-12-10): Live at four frames a call, not the
registered pick.**

* Four frames cost Live 0.008 of F on clean audio and nothing in the room.
* Zero at four frames saves only 0.3 ms a frame more.
* The core's `BeatThisLiveConfig`, `dump_analysis --beat-this-live` and
  `tiktak listen --beat-this-live` now default to four frames.
* Zero stays a contender for the fresh room session, which is where it can be
  settled.

**The core path reproduces the replay.** End to end through the core at four
frames, on the 200 Holdout excerpts, mean F is 0.786 against the replay's 0.784
(+0.001 [−0.003, +0.005]), with no failed run in 600. Release blocks are
identical, and probabilities agree within 7e-6.

**What this cannot say:** the phone's cost; a live microphone and the click
coming back through it; anything past thirty seconds; tempo changes.

## The phone's beat window costs 0.007 F on clean GTZAN and nothing in the room

`beat_window/evaluate_summary.json` holds the measurement registered in
`eval/PREREGISTERED_beat_window.md`.

**Why it was run.** An observation-fed `LiveTracker` still floors its beat
window at 1.5 hops of the spectral-flux ODF it never runs.

* Through `dump_analysis`, a 22,050 Hz GTZAN file therefore ran at **0.0871**
  of a period. That covers every GTZAN figure for Beat This! Live above.
* The 48 kHz P1-B0 takes ran at **0.05**.
* The C API, and so the phone, runs at **0.05** at any rate.

**Setup.**

* **Build:** clean tree at `9b12bf9`.
* **Stream and tracker:** live_k4 with the frozen Live parameters, seeds
  {1, 2, 3}.
* **Arms:** the only difference is the window, `--live-beat-window 0.0871`
  against `--live-capture-config 1`.

**Both validity checks passed.**

* Every row ran at its arm's registered window, as `dump_analysis` reports
  it.
* The GTZAN arm reproduced the registered live_k4 rows bit for bit: 2,037 on
  Fresh and 600 on Holdout. The phone arm did the same for all 357 room rows.

| set | F at 0.0871 | F at 0.05 | 0.05 − 0.0871 | usable, 0.05 − 0.0871 |
|---|---:|---:|---|---|
| **Fresh** (679, primary) | 0.764 | 0.756 | −0.007 [−0.011, −0.004] | −0.7 pt [−1.8, +0.4] |
| Holdout (200) | 0.785 | 0.776 | −0.008 [−0.016, −0.001] | −0.5 pt [−2.3, +1.3] |
| Room (20 songs) | 0.723 | 0.724 | +0.002 [−0.009, +0.010] | +2.5 pt [−0.4, +6.3] |
| Loopback (20 songs) | 0.818 | 0.811 | −0.007 [−0.023, +0.012] | −0.8 pt [−6.7, +5.0] |

**Rule outcome: pin the GTZAN window.**

* The phone's window is not non-inferior at the 0.01 margin (p = 0.075 against
  α = 0.025). It loses, though by less than the margin.
* The usable guard was met, at −0.7 points.
* Holdout replicates the loss.
* The room is level, with an interval that includes zero. It does not
  contradict Fresh, so the registration does not escalate it.

**Decision (owner, 2026-12-10): pinned.** `tuneForBeatThisLive` now sets the
window to 0.0871 at every capture rate.

* It takes the exact double the 22,050 Hz floor produced, so every GTZAN
  number above stands bit for bit.
* The C API, `tiktak listen --beat-this-live` and 48 kHz files through
  `dump_analysis --beat-this-live` move from 0.05 to 0.0871.
* The BeatNet and spectral-flux paths are untouched.

**What this cannot say:** the phone itself; any window other than these two;
whether 0.05 would want different tracker parameters.

## Subtracting the click, in the digital loop: most of the way back to no click, and it stops

`closed_loop/dry_run_seven_arms.json` and `closed_loop/dry_run_made_up_room.json`
are the dry runs that Amendments 1 and 2 of
`eval/PREREGISTERED_closed_loop_room.md` ask for.

**No room has heard this yet.** The canceller's settings were chosen in this
loop, on this programme. These runs check that what was built works, and test
nothing.

* **Build:** clean tree at `3098a55`. Every pass measured its own round trip
  and ends in a minute of silence.
* **Straight:** the click comes back 40 ms later, otherwise untouched.
* **Made-up room:** the click comes back through `eval.closed_loop path`. That
  is the direct sound, five early reflections, and a 0.4 s diffuse tail 10 dB
  under the direct sound, which is longer than the 150 ms the canceller
  models. The music comes straight back in both, so `l0` is one pass.

| own click | F, straight | F, made-up room | removed in the gaps | last click after the music |
|---|---:|---:|---|---|
| not played (`l0`) | 0.764 | — | — | 13 s |
| gated (`l1`), as ships | 0.502 | 0.513 | — | none straight; **never** in the room |
| nothing (`l2`) | 0.616 | 0.622 | — | **never**, either way |
| subtracted (`l5`) | **0.744** | **0.689** | 41 and 34 dB | 27 s and 19 s |
| subtracted, gated when alone (`l6`) | **0.731** | **0.750** | 45 and 32 dB | 17 s and 13 s |

"Never" is still clicking between 55 and 60 s after the music. Those three
passes were locked at 25 to 30 s as well: 0.78 and 0.74 for `l2`, 0.51 for
`l1` in the made-up room. The quiet click, `l3` and `l4`, ran straight only:
0.542 gated and 0.716 ungated, and the ungated one never stops either.

Paired over the 20 takes, `l5` then `l6`:

| against | straight | made-up room |
|---|---|---|
| nothing (`l2`) | +0.127 [+0.047, +0.219], +0.114 [+0.046, +0.184] | +0.067 [+0.003, +0.133], +0.128 [+0.055, +0.210] |
| gated (`l1`) | +0.241 [+0.153, +0.330], +0.228 [+0.148, +0.308] | +0.175 [+0.078, +0.268], +0.237 [+0.149, +0.322] |
| no click (`l0`) | -0.020 [-0.082, +0.041], -0.033 [-0.075, +0.002] | -0.076 [-0.152, -0.014], -0.014 [-0.070, +0.049] |

* **Against no click at all,** three of the four intervals reach zero. The
  fourth is `l5` through the made-up room.
* **Self-sustain in the gaps.** The subtracting arms' locked share is +0.09 to
  +0.14 over the silent click's, with every interval through zero. The
  ungated arm's is +0.24 and +0.28, with neither.
* **The two subtracting arms** differ by -0.013 [-0.060, +0.035] and +0.061
  [-0.017, +0.174], so twenty takes cannot tell them apart on F. In the final
  silence the gated one stops 11 and 6 s sooner.
* **The empty-room rule** fired on 75% and 71% of the clicks in the gaps and
  on every click of the final silence. Under the takes it fired on 15 of 1,087
  clicks and 35 of 1,040. All but five and six of those were in one take,
  `classical.00075`, where the click is 8 dB above the music. After a louder
  take, music that quiet is 20 dB down, and it reads as an empty room until
  forty clicks have said otherwise.

**Validity.** Each pass measured its round trip from six probe clicks: 40.00 ms
straight, and 40.13 ms through the made-up room, where the matched filter
lands a little late on a reverberant click. The scorer recovered the 40 ms lag
exactly at the first take and at the last. The path model was never moved, and
the estimate ended at full trust.

By the amended rule both ways back read "proceed": more than 20 dB removed,
`l6` no worse than `l2`, and `l6` not keeping itself going by any of the three
measures. For a dry run that says the build is fit to take to a room, and
nothing more. The five arms without subtraction reproduce the five-arm dry run
below to the digit, and with it the "keep the gate" branch for the ungated
arms.

### What the first dry run of these two arms found

`closed_loop/first_dry_run_seven_arms.json` and
`first_dry_run_made_up_room.json`, clean tree at `b64a9d6`. They are kept
because they changed the build and the rules.

Straight back, `l6` reached the final silence at 219 BPM. A beat there is
274 ms, the empty-room gate was 350 ms, and the tracker was handed no frames
at all. A tracker that hears nothing keeps the confidence it had. Here that
was 0.09, and it handed out 109 beats in 30 s, the last of them 0.2 s before
the end. The registered measure, a confidence under 0.25, passed it.

* **The gate** now ends 130 ms before the next click is due.
* **The silence** is a minute, and "keeps itself going" has a third measure:
  a beat between 55 and 60 s after the music when `l0` has none.
* **Each pass** records which clicks were gated as alone.

The 130 ms was chosen on a synthetic programme: a drum pattern over a steady
bed for 40 s, then a minute of nothing. Six seeds at each of 125 and 160 BPM,
both ways back:

| the gate ends | last click after the music | still clicking a minute on |
|---|---|---:|
| 350 ms after the click, whatever the tempo | 19 to 60 s | 7 of 24 |
| **130 ms before the next click** | 18 to 30 s | 0 of 24 |
| 190 ms before | 18 to 35 s | 0 of 24 |
| 250 ms before | 16 to 60 s | 1 of 24 |

On the same programme at six tempos, a silent click's last beat came 21 to
23 s after the music, and `l5`'s 19 to 42 s after.

### Seen on the way

* **The shipped gate does not stop a metronome through the made-up room.**
  The click's tail outlasts the 55 ms gate. `l1` is locked at 0.51 half a
  minute after the music and still clicking at a minute. Straight back it
  stops at once.
* **The empty-room rule has two blind spots.** It compares the room just
  before a click with what the room usually is there.
  * A programme that is silent before its beats, a dry drum machine, gives it
    nothing to compare. Through the made-up room both subtracting arms were
    then still locked 30 s after such a programme stopped, at 0.46 to 0.61.
  * At 185 BPM through the made-up room it did not fire either: the next
    click comes before the last one's reverberation has died away.
* **A quiet take after a loud one** is gated as an empty room, as
  `classical.00075` was. On that take the subtracting arms score 0.12 to 0.17
  with the gate and without it, against 0.38 with no click. The click is
  louder than the music there, and the gate is not what costs it.

### What a digital loop leaves out

* A speaker that distorts, a microphone with a noise floor, and a room that
  reverberates the music as well as the click. After the music here there is
  digital silence, in which whatever subtraction leaves is the only sound.
* The click's level. It is the one set digitally, 8 dB under the music. A
  phone clicking beside its own microphone, with the music across the room,
  may hear its click well above the music. That is the `--external` session,
  which is not registered yet.

## 2048 particles off RWC: a real gain everywhere, below the bar on Harmonix

`particles_2048/*.json`, per-track records in `per_track/particles_2048/`,
answering `eval/PREREGISTERED_particles_2048.md`.

* **Build:** one binary (SHA-256 `8494fd25622e…`), clean tree at `3e139eb`.
* **Model:** BeatNet `model_1`.
* **Design:** three seeds, paired seed by seed. The 512 arms on Harmonix and
  GTZAN's default seed are batch three's runs of the same binary with the same
  flags. Unchanged paths reproduce exactly, so these are reused as registered.

| corpus | beat F, 512 → 2048 | per seed | usable | episode-free |
|---|---|---|---:|---:|
| GTZAN (held out) | 0.690 → 0.705 | +0.014 +0.017 +0.016 | **+0.019** | -0.002 |
| Harmonix | 0.804 → 0.812 | +0.007 +0.009 +0.007 | +0.005 | -0.007 |

**Cost.** Run single-process and interleaved on ten recordings, 2048 particles
take **1.53 times** the wall time per second of audio: 0.032 s against 0.049 s
on this desktop. The whole live path gets slower, BeatNet included.

*Registered decision:* 2048 had to raise beat F by at least 0.010 on both
corpora, with every seed positive and no loss in usable or episode-free beyond
twice the across-seed SD.

* **GTZAN** meets all of it.
* **Harmonix** has every seed positive and passes the guard, but its mean,
  +0.008, is under 0.010.

**512 stays.** The rule's fallback wording, "reported as RWC-only", does not
fit the data, so it is corrected here. The beat-F gain has the same sign on all
three corpora and every seed: RWC +0.020, GTZAN +0.016, Harmonix +0.008. It
also cuts the across-seed SD of beat F by two thirds or more. What it does not
do is clear the materiality bar on Harmonix, and it costs half as much compute
again.

Whether that trade is worth it is a product question. On a phone it needs the
phone's own cost measurement, which this desktop timing does not stand in for.

## The closed loop, dry run: without the gate the metronome never stops

`closed_loop/dry_run.json` is the dry run that
`eval/PREREGISTERED_closed_loop_room.md` requires before any room pass.

* **What ran:** the five registered passes through `tiktak loop --simulate-ms
  40`. This is the digital loop through the same code as the room session,
  with no speaker, room or microphone.
* **Build:** clean tree at `117234f`.
* **Programme:** P1-B0's 20 held-out GTZAN excerpts. The tracker runs straight
  through them.
* **Click:** -8 and -20 dB against the music, measured rather than nominal.

| arm | F | usable | gap locked share | gap confidence trend | after 30 s of silence |
|---|---:|---:|---:|---:|---|
| silent click | 0.764 | 0.60 | 0.69 | -0.17 | stopped after 13 s |
| -8 dB, gated | 0.502 | 0.15 | 0.61 | -0.12 | stopped at once |
| -8 dB, ungated | 0.616 | 0.45 | **0.93** | +0.08 | **still clicking, confidence 0.78** |
| -20 dB, gated | 0.542 | 0.20 | 0.71 | -0.07 | stopped at once |
| -20 dB, ungated | 0.716 | 0.55 | **0.96** | +0.11 | **still clicking, confidence 0.81** |

Read against the registered rule, as the no-room control and not the decision:

* **F.** The ungated arms beat the gated ones by +0.114 [+0.04, +0.19] and
  +0.174 [+0.07, +0.28]. The bench's finding reproduces through the desktop
  metronome.
* **Self-sustain.** The ungated arms also keep themselves going. Their gap
  locked share exceeds the silent click's by +0.24 [+0.13, +0.37] and +0.27
  [+0.16, +0.40], and 30 s into silence they are still clicking at 0.78-0.81
  confidence. The gated arms stop at once; the silent click coasts for 13 s,
  then stops.
* **What the rule says here.** In a digital loop the rule's "keep the gate"
  branch fires, and it fires on self-sustain, not on F. The bench (G3, G7)
  never looked at silence, because a recording ends when its music does, and
  this is what the independent review asked about. Whether a real speaker,
  room and microphone feed the click back as faithfully is what the room
  session will answer.
* **A separate question.** With no click at all, the tracker still coasts
  about 13 s past the end of the music. A metronome that keeps clicking that
  long after the music stops is a product question of its own, apart from the
  gate.

**Validity.** The scorer recovered the simulated 40 ms lag exactly, at both the
first and the last take. The click ratios came out at -8.05 and -20.05 dB.

## The level floor in a real room: a gain in every cell, too few excerpts to decide

`p1b0_level_floor/p1b0_level_floor.json`, answering
`eval/PREREGISTERED_p1b0_level_floor.md`.

* **Material:** the 119 aligned P1-B0 takes, 79 phone room takes and 40
  loopback.
* **Run:** one binary, clean tree at `97f7ca1`, BeatNet `model_1`.
* **Design:** three paired seeds per arm, with the excerpt as the unit.

A three-take smoke run checked the script after the registration was written
and before it was committed. The registration did not change.

| cell | F, floor off | F, floor on | difference [95% CI] |
|---|---:|---:|---:|
| near, normal (19 excerpts) | 0.502 | 0.547 | +0.045 [-0.083, +0.176] |
| far, normal | 0.372 | 0.397 | +0.025 [-0.124, +0.166] |
| near, quiet | 0.365 | 0.455 | +0.090 [-0.065, +0.249] |
| far, quiet | 0.283 | 0.371 | +0.088 [-0.060, +0.221] |
| loopback, normal | 0.735 | 0.746 | +0.010 [-0.031, +0.049] |
| loopback, quiet | 0.703 | 0.726 | +0.024 [-0.031, +0.080] |

*Registered decision:* the primary is the two quiet cells, averaged per
excerpt. It gains **+0.089 [-0.033, +0.209]**, which clears +0.05, but its
interval reaches zero. The result is therefore **underpowered**, and the floor
stays off. To reach ±0.05, the quiet cells need 126 [73, 269] captures and the
normal cells 107 [62, 228]. The harm check, +0.042 [-0.070, +0.152], shows no
loss.

What the run does say, with that uncertainty attached:

* **Direction.** The sign agrees with the bench in all six cells, and the gain
  is largest where the captures are quietest.
* **The level is a minority of the room's loss.** Against each arm's own
  loopback, the quiet cells lose 0.34 and 0.42 without the floor, and 0.27 and
  0.36 with it. That is a fifth recovered at best; the rest is the room itself,
  as the earlier repairs found.
* **Usable is too sparse to read in a room.** Each cell has 0-4 usable excerpts
  of 20. The far cells drop from 2-3 to 0-1, and the near cells do not move.
* **Episode-free moves both ways.** Far/normal goes from 0.58 to 0.42, and
  near/quiet from 0.43 to 0.68. Twenty excerpts cannot separate that from noise.

The seed SDs of each cell's mean F run 0.005-0.048. That is well under the
between-excerpt spread, which is what sets these intervals.

## The octave hold does not carry to Harmonix; the level floor earns a phone test

`octave_hold_and_level_floor/*.json`, per-track records in
`per_track/octave_hold_and_level_floor/`, answering
`eval/PREREGISTERED_octave_hold_and_level_floor.md`. Fourteen arms, one binary,
clean tree at `badfe76`. BeatNet `model_1`, `--live-sample-hz 50`, macro over
corpora with n >= 30, differences from `eval/compare_live_runs.py`. Every arm
whose code path is unchanged reproduces its earlier counterpart exactly, on
every recording:

* RWC at -24 dB, against batch one;
* GTZAN at 0 dB, against the click-gate run;
* Harmonix hold-off at the default seed, against batch one.

### C — the hold, on the corpus it was not tuned on

Harmonix, 581 aligned recordings, three seeds each (the default, 1 and 2):

| configuration | episode-free per seed | mean (SD) | usable mean (SD) | beat F | correct time |
|---|---|---:|---:|---:|---:|
| hold off | 0.461 0.456 0.451 | 0.456 (0.005) | 0.376 (0.008) | 0.804 | 0.777 |
| hold 20 s | 0.441 0.453 0.441 | 0.445 (0.007) | 0.372 (0.001) | 0.799 | 0.762 |
| hold minus off | | **-0.012** | -0.004 | -0.005 | -0.015 |

Seed by seed, beat F falls 0.004-0.005 and correct time 0.014-0.016, every
paired interval clear of zero.

*Registered decision:* the hold needed an episode-free gain above twice the
larger SD (0.014), no fall in usable, and correct time not down by 0.03. It
loses on episode-free, usable falls slightly, and only the guard holds. **The
hold stays off**, and RWC's +0.047 is reported as RWC-only.

That reading assumes the core's `OctaveHold` behaves as the research seam did
on RWC, and an unregistered implementation check confirms it
(`check_core_hold20_rwc.json`, same binary, default seed). Against batch one's
`q2_debounce20_rwc`, every usable, strict and episode-free verdict is
identical. 304 of 328 recordings are identical in every respect, and beat F
differs by 0.0004 [-0.0013, +0.0002]. The core hold reproduces the seam's
+0.028 usable and +0.047 episode-free on RWC exactly, so Harmonix's loss
belongs to the corpus, not to the port.

### L — the level floor

`--live-level-floor -20` against the matching unfloored arm:

| corpus, input | beat F unfloored → floored | usable unfloored → floored |
|---|---|---|
| RWC, -24 dB | 0.455 → **0.559** | 0.132 → 0.152 |
| RWC, -12 dB | 0.541 → 0.554 | 0.139 → 0.157 |
| RWC, 0 dB | 0.572 → 0.565 | 0.164 → 0.174 |
| GTZAN, 0 dB (held out) | 0.691 → 0.687 | 0.459 → 0.459 |
| SMC, -24 dB | 0.136 → 0.222 | 0.018 → 0.037 |
| SMC, 0 dB | 0.235 → 0.232 | 0.032 → 0.028 |

*Registered decision:* at -24 dB on RWC the floor had to recover at least half
of the loss in both beat F and usable. It recovers 0.104 of the 0.117 beat F
lost (89%) and 0.020 of the 0.032 usable (62%). GTZAN at 0 dB loses nothing on
usable, which is within the noise floor. Both conditions hold, so **the next
step is the P1-B0 phone captures**, registered separately before they are
scored. Until then the floor stays off.

Two things the rule did not ask about, reported so that the phone test is read
with them in mind:

* **GTZAN beat F.** At 0 dB it falls 0.004 [-0.008, +0.000]. That is about 2.5
  times RWC's across-seed beat-F SD, from lifting its quieter excerpts.
* **SMC wrong-level episodes.** At SMC's own level the floor lowers
  episode-free by **0.083** [-0.143, -0.023]. Lifting quiet recordings makes the
  tracker more active (0.54 to 0.58 of the time) and more confident (median
  0.15 to 0.19), and more of that activity is at a wrong level. Correct time
  moves -0.008.
  * The same effect runs the other way at -24 dB unfloored. There SMC's
    episode-free reads 0.465, against 0.309 at 0 dB, only because a starved
    tracker is active 34% of the time. The floor restores both the activity and
    the 0.309.
  * An episode-free rate is only comparable between arms that are active for a
    similar share of the time.

## On the bench, the click gate costs far more than the click it hides

`click_gate_and_antialias/*.json`, per-track records in
`per_track/click_gate_and_antialias/`, answering
`eval/PREREGISTERED_click_gate_and_antialias.md`. Seventeen arms, one binary,
clean tree at `5bc76b7`. BeatNet `model_1`, `--live-sample-hz 50`, macro over
corpora with n >= 30, differences from `eval/compare_live_runs.py`. The closed
loop mixes the core's own click (a 1046.5 Hz tone burst, nominal peak 0.75)
into the input at every beat the tracker hands out, with a zero round trip.
`--live-click-gate` calls `gateClick` exactly where `LiveMetronome` does: every
beat, unconditionally, at the predicted beat. The noise floor is Q1's
across-seed SD below — 0.005 usable, 0.016 episode-free, 0.0015 beat F —
measured on RWC and applied to GTZAN as registered. One SD is a weak bar. It can
carry the gate's effects, which are thirty to seventy SDs with paired intervals
far from zero. The small differences here cannot rest on it: G3 against G0 on
RWC, A1's +0.020 and the G4/G5 comparisons would need paired arms on several
identical seeds before they could decide anything.

**What this bench is, and is not.** The click is mixed in digitally, with no
acoustic delay, no echo, and no colouring by a speaker or microphone. Only
BeatNet was measured; the spectral-flux path was not.

The gains scale the click's nominal amplitude, not its level against the music.
Measured afterwards, against each recording's own level:

* At "0 dB", the click's power averaged over one annotated beat is a median
  6.8 dB under the music's on RWC (IQR 2.4-11.7 dB under) and 8.4 dB under on
  GTZAN. Its loudest 50 ms sits 3-4 dB under the music's loud moments.
* At "-12 dB", the beat-averaged power is 19-20 dB under.

Every conclusion below is about this digital loop. Whether it holds through a
real speaker and microphone is for a closed-loop room test (see the fourth
cell). The levels come from `eval/click_music_ratio.py`
(`click_gate_and_antialias/click_music_ratio.json`).

| arm, difference against G0 | RWC usable | RWC beat F | GTZAN usable | GTZAN beat F |
|---|---:|---:|---:|---:|
| G0 baseline (level) | 0.164 | 0.572 | 0.459 | 0.691 |
| G1 gate only, nothing to hear | **-0.157** | **-0.144** | **-0.369** | **-0.186** |
| G2 click -12 dB, gated: speaker mode as `main` ships it | -0.159 | -0.146 | -0.367 | -0.184 |
| G3 click -12 dB, not gated | -0.012 | -0.041 | -0.023 | -0.024 |
| G6 click 0 dB, gated | -0.157 | -0.171 | -0.358 | -0.195 |

On usable, G1 has no recording better and 59 worse on RWC; none better and 369
worse on GTZAN.

*Registered decisions:*

* **G1 against G0.** The gate by itself loses thirty to seventy times the noise
  floor. Headphone mode is a product feature: a shell that gates a click the
  microphone cannot hear throws away most of what the tracker can do.
* **G2 against G0.** A loudspeaker, as shipped, costs nearly everything.
* **G3 against G2.** G3 is far better, not merely no worse. On RWC usable it
  gains +0.147 [+0.114, +0.182], with 55 recordings better and none worse. On
  GTZAN it gains +0.344 [+0.314, +0.374], 348 better and 4 worse. On this
  bench, at -12 dB nominal, the gate buys nothing. On usable it costs more
  than ten times what the click does, and on beat F three to seven times.
* **G4 against G1, G5 against G2.** Zeros are no worse than the mask on usable
  or episode-free: all eight differences lie within ±0.023, every interval
  through zero. The mask's argument was right in principle and immaterial in
  practice. It keeps a small beat-F edge in all four comparisons (0.000 to
  0.008). The mask is bit-identical when there are no gaps, so it stays.

**Why the gate is so expensive.** `gateClick` drops every frame whose window
overlaps the span from 5 ms before the tracker's own beat to 50 ms after it.
That is about a quarter of all frames at 120 BPM. When the metronome is right,
those frames are exactly where the music's beats are, so the filter is starved
of the evidence it concentrates on.

* Median final confidence falls from 0.28 to 0.06 on RWC, below the 0.25 lock,
  and from 0.86 to 0.39 on GTZAN.
* Octave switches, reacquisitions included, rise from 87 to 148 an hour on RWC.
* AMLt falls with CMLt (0.58 to 0.41 on RWC), so this is not a clean off-beat
  lock: the tracker keeps losing and retaking the beat.

**What the ungated click does.** On the bench, the C API's old warning ("Declare
its own click") is half right. Ungated at -12 dB, the tracker hears itself:

* Its confidence is inflated: median 0.84, against 0.28 on RWC.
* 22% of RWC recordings emit more than 1.5 times the annotated beats, against
  8% at baseline. That is the signature of a lock onto its own output.

"Stops following the room" is not what the endpoints show, though: correct
time moves -0.022 on RWC and -0.003 on GTZAN. So, on the bench, the confidence
reported with an audible, ungated click is inflated, which is a finding of its
own.

G6 shows that a louder click also leaks through the gate: -0.025 beat F against
G2 on RWC. The LSTM has already heard the click by the time its frame is
dropped, as `live.cpp` says.

The registered arms leave one cell empty: a loud click without the gate. It
decides whether the gate is removed or redesigned, and it is registered on its
own, before running, as `PREREGISTERED_click_gate_loud_ungated.md` on the
harness branch.

### The fourth cell: a loud click without the gate

`click_gate_and_antialias/g7_loud_nogate_*.json`, answering
`eval/PREREGISTERED_click_gate_loud_ungated.md`. Same binary (SHA-256
`9cb7961c4d02…`), clean tree at `bf085dd`, default seed.

| usable, difference | RWC | GTZAN |
|---|---:|---:|
| G7 against G6: what the gate does at 0 dB | **+0.120** [+0.090, +0.152] | **+0.261** [+0.232, +0.290] |
| G7 against G0: a loud click, ungated | -0.037 [-0.064, -0.012] | -0.097 [-0.120, -0.076] |
| G3 against G0: a -12 dB click, ungated (for scale) | -0.012 | -0.023 |

In the first row, 45 RWC recordings are better and none worse; on GTZAN, 270
are better and 9 worse. Against G0, G7 loses beat F 0.097 on RWC and 0.082 on
GTZAN, where a -12 dB click lost 0.041 and 0.024.

*Registered decision:* G7 beats G6 by far more than the noise floor on both
corpora, so on this bench the gate buys nothing at either gain measured. As the
rule itself says, that is not yet a product change.

* **Loudspeaker.** Removing the gate is a candidate for a real closed-loop
  test, in which each arm plays its own clicks and hears them through a real
  speaker and microphone. A replay of recorded music, such as P1-B0, cannot
  answer it. The test should also check whether an ungated metronome keeps
  itself going once the music stops.
* **Headphones.** No acoustic test is needed. G1 has no click in the input at
  all, so the gate there is pure loss, and `tiktak.h` now says not to call it.

The registration's own phrase, "when the click is as loud as the music", was
wrong for the reason given above: at 0 dB the click's beat-averaged power sits
7-8 dB under the music's.

**What the rule does not say, and the numbers do:** without the gate a loud
click is not free either. At 0 dB the self-lock the C API warns about is real:

* median confidence is 0.80, against 0.28 on RWC;
* 30% of RWC recordings emit more than 1.5 times the annotated beats, against
  8% at baseline and 22% at -12 dB;
* GTZAN's usable rate falls from 0.459 to 0.361.

At that gain, on the bench, dropping the gate is the better of two bad options.
Two directions could keep the music's beat and lose the click. Neither is built
or measured:

* **Suppression that knows the click.** The microphone hears a delayed copy,
  coloured by the speaker, the room and the microphone. This therefore means
  estimating at least the delay, the gain and the acoustic path, as an adaptive
  echo canceller does. Subtracting the rendered waveform is not enough. It is
  a research direction, not a cheap replacement for the gate.
* **A quieter click.** Post hoc, in all four arm-corpus pairs, the click's cost
  grows with its level against the music (Spearman -0.08 to -0.19,
  `eval/click_cost_by_level.py`, `click_gate_and_antialias/click_cost_by_level.json`). Quiet
  recordings differ in other ways too, so this is a direction, not a threshold.
  What ratio is safe in a room is for the closed-loop test; the bench's gains
  cannot say.

### Anti-aliasing BeatNet's resampler: this implementation is closed

| A1 against G0 | usable | episode-free | beat F |
|---|---:|---:|---:|
| RWC | +0.020 [-0.000, +0.042] | +0.028 | -0.005 |
| SMC | -0.005 (one recording) | +0.032 | -0.004 |

*Registered decision:* the anti-aliased front end had to gain on usable by more
than the noise floor on both RWC and SMC. It does so on RWC and not on SMC.
SMC's usable rate is 3%, seven recordings, so the rule asked a lot of it, but
beat F falls slightly on both corpora. It stays off, and this implementation, a
63-tap Kaiser low-pass at 10 kHz, is closed. That does not show anti-aliasing is
unnecessary in general: no other filter, cut-off or resampler was tried.
It also costs wall time: 19 minutes for RWC against 14.

**Reproduction.** G0 reproduces the batch-one quickfix baseline (`4554162`,
default seed) on 327 of 328 recordings exactly. The exception is RWC_P077,
beat F 0.452 against 0.384. The cause of that one divergence is not traced.

## Four diagnostics after the activation-tempo fix, and the noise floor under all of them

`quickfix_diagnostics/*.json`, per-track records in
`per_track/quickfix_diagnostics/`, answering
`eval/PREREGISTERED_quickfix_diagnostics.md`. Thirty-one arms, all clean
trees: base at `75fcde7` (main), quickfix at `4554162`. BeatNet `model_1`,
`--live-sample-hz 50`, macro over corpora with n >= 30. Differences below come
from `eval/compare_live_runs.py`, and the first thing to read is Q1, because it
changes how every other row can be read.

### Q1 — the particle draw is as large as the effects being measured

Only `--live-rng-seed` varies; RWC, five seeds each:

| cloud | usable (SD) | episode-free (SD) | beat F (SD) | verdict flips, usable / episode-free |
|---|---|---|---|---|
| 512 (ships) | 0.168 (0.005) | 0.226 (**0.016**) | 0.572 (0.0015) | 5.1% / 9.3% |
| 2048 | 0.171 (0.004) | 0.219 (0.006) | **0.592** (0.0007) | 3.5% / 5.4% |

The default seed against seed 2 — the same code — gives episode-free
**+0.026 [+0.007, +0.048]**. A paired bootstrap over recordings treats one draw
as the truth, so on this tracker it is anti-conservative. A difference in
usable or episode-free is a finding only once it clears the across-seed noise.
For a large effect the SD may be enough; a small one needs paired arms on
several identical seeds. Earlier RWC differences of 0.02-0.03 on those
endpoints (debounce, the total ban, the ensemble's cost gates) should be re-read
with that in mind. Beat F and correct time are ten times steadier.

*Registered decision:* 2048 particles beat 512 on usable by more than the SD on
two seeds of five, not four, so the default stays. Two things the rule did not
ask about stand out: 2048 gains **+0.020 beat F** at a seed SD of 0.001, and
halves-to-thirds the seed noise. Both are worth a registered run with the phone
cost measured.

### Q0 — the activation-tempo fix, on the bench

| corpus | usable | episode-free | beat F | correct time |
|---|---:|---:|---:|---:|
| RWC | -0.005 | -0.029 | +0.004 | +0.008 |
| Harmonix | +0.016 | +0.005 | **+0.009** [+0.007, +0.012] | +0.005 |
| GTZAN (held out) | +0.010 | -0.008 | **+0.006** [+0.001, +0.010] | +0.005 |

Usable and episode-free move inside the seed noise, in both directions — the
RWC episode-free row is the default seed landing lowest of five, not the fix.
Beat F and correct time rise on all three corpora. At stream origin 0 the
binning defect touched 1-2% of frames; the fix exists for the device, where it
touched a quarter to a third, and on the bench it costs nothing and gains a
little.

### Q2 — holding the octave for longer than six seconds

RWC, the research seam `--live-octave-debounce`, against the quickfix baseline:

| arm | usable | episode-free | strict | correct time |
|---|---:|---:|---:|---:|
| debounce 10 s | +0.013 | +0.027 | +0.010 | +0.002 |
| **debounce 20 s** | **+0.028** | **+0.047** | +0.020 | **-0.001** |
| debounce 30 s | +0.030 | +0.050 | +0.023 | -0.005 |
| debounce 60 s | +0.033 | +0.055 | +0.023 | -0.012 |
| total ban | +0.038 | +0.060 | +0.023 | **-0.034** |

Monotone in the hold, one-sided in which recordings move (9 better and none
worse on usable at 20 s), and 20 s clears the noise floor by more than five
SDs on usable and about three on episode-free while costing no correct time.
The total ban fails the guard at -0.034, exactly what it cost in the veto
experiment. *Registered decision:* 10-60 s are candidates, and the hold earns a
confirmatory run on Harmonix — now registered as
`PREREGISTERED_octave_hold_and_level_floor.md`, through a core implementation
(`tracking::OctaveHold`), averaged over three seeds.

### Q3 — how much the level alone costs BeatNet

Digital gain on the live input only, against 0 dB:

| gain | -24 dB | -12 dB | -6 dB | +6 dB | +12 dB |
|---|---:|---:|---:|---:|---:|
| RWC usable | -0.032 | -0.025 | -0.005 | +0.002 | -0.040 |
| RWC beat F | **-0.117** | -0.032 | -0.012 | -0.011 | **-0.068** |
| SMC beat F | **-0.099** | -0.041 | -0.018 | -0.006 | -0.012 |

The recording's own level is the optimum, and BeatNet loses on both sides of
it — the features are `log10(1 + |X|)` with nothing in front, so a level is a
position on that curve. *Registered decision:* -12 and -24 dB lose more than
twice the noise floor on RWC usable, so a boost-only level floor is worth
building; it now exists (`ml::BeatNetInput::level_floor_dbfs`, off) and its
first test is registered. The loss at +12 dB says a two-sided level window may
be worth asking about later; nothing here registered that.

## The learned path's accent gate: better with a stricter phase, but not demonstrably

`learned_accent_calibration_gtzan.json`, answering
`eval/PREREGISTERED_learned_accent_calibration.md`. Commit `79ec955`, clean
tree, 999 GTZAN recordings through `dump_analysis --learned`, split by name
hash into 488 validation and 511 held-out (`jazz.00054` is a broken file).
"Wrong" here is the README's own verdict — wrong metre, or right metre and the
annotated bar lines under-recalled — which is stricter than the "rendered F
below 0.5" of the section below, so its conditional error reads higher.

| thresholds (phase, meter) | half | coverage | wrong | conditional error |
|---|---|---:|---:|---:|
| provisional (0.25, 0.40) | validation | 65.0% | 5.3% (<= 7.7%) | 8.2% (<= 11.8%) |
| provisional (0.25, 0.40) | held-out | 66.5% | 5.9% (<= 8.3%) | 8.9% (<= 12.4%) |
| chosen (1.036, 0.420) | validation | 59.5% | 2.9% (<= 4.8%) | 4.8% (<= 8.0%) |
| chosen (1.036, 0.420) | held-out | 57.6% | 4.3% (<= 6.5%) | 7.5% (<= 11.1%) |

Bounds are the upper 95% Wilson ends, which is what the budgets (5% wrong, 10%
conditional) are applied to.

**The registered condition fails, and the provisional pair stays.** On the
validation half a much stricter phase margin (1.036) carries both budgets; on
the held-out half its point estimates stay inside them (4.3%, 7.5%) but the
upper bounds do not (6.5%, 11.1%). `evidence_gap`: that needs at least 660
independent groups and 327 shown ones with no further errors, against 507 and
292 here; the provisional pair would need 849 and 421. GTZAN alone cannot
certify this budget for either pair, and each excerpt was counted as its own
group although GTZAN repeats some artists — so the true bounds are, if
anything, wider.

What the table does say: the stricter phase margin buys about 1.4 points of
conditional error for about 9 points of coverage on held-out material. Whether
that trade is worth making is a product judgement the budget cannot make until
there is more independent material to bound it with.

## The learned file path, measured through the product's own analyser

`learned_file_path_gtzan.json` (records beside it), answering
`eval/PREREGISTERED_learned_file_path.md`. Commit `9157a09`, clean tree, one
binary, 998 of the 1000 GTZAN recordings — the corpus `small0` never trained
on. `jazz.00054` is a broken file for every arm; `disco.00049` failed once on
the learned arm with an empty error while eleven model processes shared the
machine, ran cleanly when repeated, and is not in the numbers.

| arm | beat F | CMLt | AMLt | downbeat F | rendered |
|---|---:|---:|---:|---:|---:|
| `onsets` (ships today) | 0.782 | 0.648 | 0.847 | 0.417 | 0.417 |
| `seam` (`--beat-this`) | 0.884 | 0.788 | 0.891 | 0.771 | 0.686 |
| `learned` (`--learned`, `tt_offline`) | 0.884 | 0.788 | 0.891 | 0.751 | 0.751 |

"Rendered" is what a player given one bar offset and a metre actually plays:
the phase that holds the most bar lines, extended over the grid. For `seam` that
is the model head's picks forced onto the onset path's metre.

### What it settles

**The port is the measured model, to the bit.** `seam` and `learned` produced
identical beats on all 998 recordings, and `learned - onsets` is **+0.102
[+0.087, +0.117]** beat F, +0.140 CMLt, +0.044 AMLt, 555 recordings better
against 165 worse. The gain the research seam measured is now reachable
through `tt_offline_set_model`, which is the registered replication condition.

**The registered bar condition fails, narrowly.** The resolver fed the model's
downbeat probability scores 0.751 against the head's own picks' 0.771:
**-0.021 [-0.030, -0.012]**, 198 better and 207 worse. The registration asked
for a lower bound above -0.01, so by its rule the next step is handing the
player every bar line and keeping the head's picks, not tuning the resolver.

**Post hoc, and labelled as such: the difference lives where no accent is
played.** Split by the learned path's own accent gate (the provisional
thresholds), the 65.7% it would accent score 0.903 with the resolver's bar lines
and 0.899 with the head's, with the same 7.2% of them mostly wrong; the 34.3% it
withholds score 0.459 and 0.527. The head's advantage is almost entirely on
recordings the product would not accent. And what a one-offset player can play
from the head today is 0.686, below the resolver's 0.751. Both facts argue that
the per-beat player is worth building for the movable phase on full-length
songs rather than for this 0.02.

**The accent is where the product changes most** — descriptive, provisional
thresholds, and the onset comparison was not registered:

| path | accents | of which mostly wrong | correct accent, share of all |
|---|---:|---:|---:|
| onsets | 35.2% | **39.8%** | 21.2% |
| learned | 65.7% | **7.2%** | **61.0%** |

Metre, descriptively: learned 89.5%, onsets 76.5%, "always four" 93.6% of the
992 recordings with annotated bar lines. GTZAN is four-four almost throughout
and cannot rank metre decisions (`tiktak-metre-corpora-cannot-answer`).

### What it does not settle

Thirty-second excerpts cannot show a phase slip, so nothing here speaks to the
movable phase or to full-length songs, where `small0` is train-on-test and the
fold-matched full checkpoints are needed. The accent thresholds on this path
are the cue backend's, carried over by argument; calibrating them needs a split
and its own registration.

## Session 3: a slate aligns what correlation lost, and the room loss replicates

`room_session3.json`. Three captures, clean tree at `6a13279`, twelve hashed
inputs. The takes were built by `eval/slate.py` — a short Farina sweep, a gap,
the music, a gap, the same sweep — and played once through a speaker onto a
phone.

| track | clean F | room F | Δ | head | tail | drift |
|---|---:|---:|---:|---:|---:|---:|
| `0116_goodies` | 0.976 | 0.892 | −0.084 | 27.5 dB | **22.8 dB** | 1.6 ms |
| `0707_halfwaygone` | 0.951 | **0.285** | −0.665 | 27.6 dB | 25.2 dB | 2.6 ms |
| `0837_nottonight` | 0.974 | **0.570** | −0.404 | 26.8 dB | 23.1 dB | 1.5 ms |
| **mean** | **0.967** | **0.583** | **−0.385** | | | |

The margins are the second measurement of these captures, after the section
below found that the first was reading the song as a rival to the slate. Every
F, offset and drift is bit-identical between the two runs; only the confidence
measure moved.

### What it settles

**All three aligned, with no ambiguity and no hand adjudication.** Sessions 1
and 2 lost two of eight captures to alignment: `0837_nottonight` needed a
hand-written `skip_sec` of 14.0 s with a paragraph explaining it, and
`0707_halfwaygone` was voided outright — four of seven windows agreed on
0.476 s while the coherent sum peaked at 0.910 s, 0.9 beats apart at 125 BPM,
with nothing in the recording able to settle it. The same track, the same
phone, read from a slate: one answer.

**The room loss replicates.** −0.385 of mean F against session 1's −0.390, and
the shape is the same: `0116_goodies` barely moves while the other two collapse,
with `wrong_beats`, `too_few_beats` and `wrong_octave` on both.

**Clock drift is real and small — and it is now the gate, not a footnote.**
1.5 to 2.6 ms across takes of 130 to 200 s, about 12 ppm between the playback
clock and the phone's. Two orders below a beat, and measured rather than
assumed, because the tail slate measures it directly instead of inferring it
from disagreement between thirds.

Which makes it the better check. Peak-to-sidelobe asks whether a peak looks
convincing; the two slates agreeing asks whether the *right* peak was taken,
which is the question. A head slate read one beat early does not produce a
slightly worse margin — it produces half a second of drift. The bar is 50 ms:
twenty times the observed maximum, ten times below a beat, and nothing between
those scales needs a decision, so unlike the margin it has no tunable in it. The
margin stays as the secondary signal because it notices a capture degrading
before it fails outright.

### What it does not settle

Three captures, one room, one phone, one session, and two of the three tracks
are the same ones sessions 1 and 2 used. This is agreement, not independent
confirmation, and it is a check on the *procedure* rather than a corpus.

### The 0.4 dB scare was two unswept constants, not a weak slate

The first pass at these six margins cleared the 12 dB bar by 0.4 dB on the tail
slate of `0116_goodies`, and the obvious reading — the slate is too quiet — was
wrong. A longer or louder slate would have bought margin while leaving the
actual cause in place.

Five of the six limiting sidelobes sat at **+53 to +61 ms** from their peak: the
slate's own room response, counted as a rival to itself because `GUARD_SECONDS`
was guessed at 50 ms while this room measures RT60 0.33 to 0.37 s. Clearing that
ridge is worth 8 to 14 dB on those five.

The sixth — the one that set the bar — had its rival at **−1999.3 ms**, and no
guard width reaches that far. It was the far edge of the tail search window.
`build_take` leaves `LEAD_SECONDS` of silence between the music and the trailing
slate, the window was ±2.0 s, so it read the end of the song as a candidate
slate. The head window cannot be tightened, because the capture's start offset
is exactly what is unknown; the tail's can, because once the head is found the
tail is known to within clock drift — 1.5 to 2.6 ms.

Both constants are derived from the take's geometry rather than chosen from the
sweep, and that matters here: across the grid the worst margin moves **15 dB**
with the signal, room and phone unchanged, so picking the best cell would have
produced a number that could not be defended. The guard is at least twice the
measured ridge and under half a beat at 200 BPM; the tail window is bounded
below by drift and above by `LEAD_SECONDS`.

| | worst of six |
|---|---:|
| guard 50 ms, tail ±2.0 s (as run) | 12.391 dB |
| guard 125 ms, tail ±1.0 s | **22.797 dB** |

Headroom 0.4 dB → 10.8 dB, with no new recording and no change to the protocol.
The re-run above is the same harness on the same captures: every F, offset and
drift identical, only the margins moved.

A third finding from the same sweep, now fixed: at a ±0.25 s window the
measurement returns **0.180 dB**, because once the peak and its guard are removed
less material remains than the slate itself and the "sidelobe" is another sample
of the same ridge. That reads as a ruined capture when it is a misconfigured
search, so a bounded search refuses below `slate + 2·guard` instead of scoring
it.

What is still room-specific: the 55 ms ridge belongs to this room and should be
rechecked in a new one. The window argument is structural — the music is always
`LEAD_SECONDS` away by construction, and drift is a property of the two clocks.

And the general lesson, which is not about slates. The artifact recorded
`threshold_db` and neither the guard nor the window: the one number worth
nothing next to the two worth 15 dB. Read on its own afterwards it said
"12.4 dB against a 12.0 bar" and gave no way to discover which guard produced
that. **A constant that is not in the artifact is no better than a variable
one**, so both now travel with every margin they decide — along with the search
widths, and the drift bar beside the drift.

The tail width itself stopped being a constant. `lead_seconds` is in every
layout, so the window is a fraction of the take's own pause with a 1.0 s
ceiling. On the shipped takes that is exactly 1.0 and nothing moved; the point
is that lengthening the gap before the tail slate — which the AGC hypothesis
below would have us do — can no longer silently put the window back inside the
music. The guard stays fixed on purpose: deriving it from the capture's own
response would let a smeared, bad capture earn a wider guard, a higher margin
and a pass.

### A mistake this artifact exists to prevent

The first pass at these numbers was run from a terminal with the audio and the
annotation paired by hand, taking `annotations/harmonix/.../*.beats` instead of
the `normalized/harmonix/*.csv` the manifest names — the latter carry Harmonix's
corrected offsets. `0116_goodies` scored **F 0.003 clean**, which is what
exposed it. The other two still read 0.95 with the wrong annotation, so on two
recordings of three the error was invisible and would have travelled.

The harness takes its items from `load_corpus` and cannot make that pairing.

## The octave residue is real: accenting a perfect observation does not fix it

`accented_oracle_rwc.json`, answering `eval/PREREGISTERED_accented_oracle.md`.
All 328 RWC recordings, four arms on the same synthesised activation, no
failures, clean tree at `785b95b`.

Both oracle runs ended with `wrong_octave` as almost the only surviving failure,
and both recorded the reason that might prove nothing: the bump is the same
height on every beat, so it removes the amplitude difference that tells a level
from its double. This tested that excuse.

| corpus | n | `flat` | `accent_0.5` | `accent_0.25` | `accent_0.5_shuffled` |
|---|---:|---:|---:|---:|---:|
| RWC-Classical | 61 | 0.033 | 0.033 | **0.000** | 0.016 |
| RWC-Genre | 102 | 0.569 | 0.559 | 0.549 | 0.578 |
| RWC-Jazz | 50 | 0.520 | 0.480 | **0.380** | 0.500 |
| RWC-Pop | 100 | 0.810 | 0.830 | 0.800 | **0.840** |
| RWC royalty-free | 15 | 0.867 | 0.867 | 0.867 | 0.867 |
| **all** | 328 | **0.549** | **0.546** | **0.512** | **0.555** |

`flat` reproduces 0.549 exactly, which is the validity check the registration
demanded before any other column could be read.

**The registered condition fails on both halves.** The better true accent gains
**−0.003** against a bar of +0.05, and the deeper accent loses 0.037. Accenting
a perfect observation does not help; it hurts, and more accent hurts more.

### The control is the finding

`accent_0.5_shuffled` — the same amplitude pattern applied to the **wrong**
beats, bar phase rotated by an offset from the recording's own name — scores
**+0.006**, above the correctly aligned accent's −0.003.

The tracker does not use where the accents are. Misaligned accents do
marginally better than aligned ones, so what little moves is amplitude variation
and not metre. This is the outcome the registration named in advance as the one
the control existed to catch, and it is the second time in this repository that
an octave arm has come in behind its own shuffled control.

### Why the octave share falls while the result gets worse

| arm | usable | failures | `wrong_octave` share | absolute octave failures | mean F |
|---|---:|---:|---:|---:|---:|
| `flat` | 0.549 | 148 | 0.899 | ~133 | 0.846 |
| `accent_0.5` | 0.546 | 149 | 0.832 | ~124 | 0.808 |
| `accent_0.25` | 0.512 | **160** | 0.744 | ~119 | **0.786** |

The share of failures blamed on the level falls, and reading that alone would
suggest accents help. They do not: total failures rise from 148 to 160 and mean
F falls by 0.060. Accenting buys about fourteen fewer octave failures and pays
about twenty-six more of everything else, because lowering three beats in four
takes signal out of the beat channel. A share is a ratio, and this one improved
by growing its denominator.

### What this settles, and what it costs

**The residue is not an instrument artefact.** A perfect observation — even one
carrying clean bar-level accents — leaves the metrical level unresolved. The
caveat both oracle sections carried is now discharged: their octave residues
stand.

That makes five independent negatives on the octave: the anchor-margin gate, the
freeze and abstain policies, the downbeat head, the octave button, and now the
accented oracle. Nothing tried on either the observation side or the decoder
side has moved it.

**So a front end must not be expected to fix the level by producing better
beats.** Train it for what the oracle says is there — Harmonix `usable` 0.365 to
0.952, precision failures gone entirely — and treat the octave as a separate
unsolved problem, which the ×2/÷2 control already addresses from the user's
side.

### The limit of this test, named rather than left implicit

The accent measured is **bar-level**: downbeats at full height, every other beat
scaled. That is the accent the annotations support and the one registered. A
**beat-level** strong-weak alternation — the cue that would speak directly to P
against 2P rather than to the bar — was not tested and is not answered here.
It would need its own registration, and after five negatives it needs a reason
to expect a different answer before it earns one.

## The causal teacher gate: half the advantage survives, and it does not reach the product yet

`causal_teacher_gtzan.json`, answering `eval/PREREGISTERED_causal_teacher.md`.
Forty GTZAN clips on a fixed stride, 297 prefix passes each, no failures, clean
tree at `c77294f`. Every arm — BeatNet included, via `--dump-activation` and
replay — enters the same `LiveTracker` through `--live-activation`, so nothing
here is a difference of delivery.

| arm | mean F | usable | share of the advantage |
|---|---:|---:|---:|
| `beatnet` | 0.7112 | 0.525 | 0.000 |
| `at_most_0.1s` | 0.7841 | **0.525** | **0.533** |
| `at_most_0.2s` | 0.8095 | 0.600 | 0.718 |
| `at_most_0.3s` | 0.7949 | 0.600 | 0.611 |
| `at_most_0.5s` | 0.8060 | 0.600 | 0.693 |
| `offline` | 0.8481 | 0.725 | 1.000 |

**The registered condition is met.** At the tightest bound, 53.3% of the
teacher's advantage survives, against a registered bar of 50%. The advantage
itself measures +0.1369, which reproduces the +0.138 obtained independently by
`beat_this_front_end` — a consistency check across two scripts and two runs.

So most of Beat This!'s edge is the model rather than the lookahead, and a
causal student has something real to be aimed at. That was the last open gate
before training.

### The pass is narrower than the headline

`usable` does not move at the tightest bound: 0.525 for BeatNet and **0.525**
for `at_most_0.1s`, on the same forty clips. F rises by 0.073 and the product
verdict does not change at all. Usability only appears at `at_most_0.2s` and
even then reaches 0.600 against the unbounded 0.725.

The live metronome's own lookahead is 50 ms before buffer and round trip, so
`at_most_0.2s` is not obviously affordable. What the gate licenses is training;
it does not promise that matching a bounded teacher would be felt by a user.

Why the F gain does not convert is visible in what still fails:

| arm | failing | `too_few_beats` | `wrong_beats` | `wrong_octave` |
|---|---:|---:|---:|---:|
| `beatnet` | 19/40 | 1.00 | 0.95 | 0.53 |
| `at_most_0.1s` | 19/40 | 0.89 | 0.79 | 0.37 |
| `offline` | 11/40 | 0.91 | 0.73 | 0.45 |

Precision and recall both improve — p70 0.732 → 0.822, r70 0.706 → 0.769 — and
the same nineteen clips still fail, because they were failing by margins wider
than the gain. This is the same shape the Harmonix oracle showed from the other
end: a better observation moves the beat metrics first and leaves the level.

### What must not be read from this

**The curve is not monotone and n is 40.** `at_most_0.2s` scores above
`at_most_0.3s`, and `at_most_0.5s` sits below `at_most_0.2s`. At this sample
size the ordering between the three loosest arms is noise; only the gap between
the tightest arm and the ends is large enough to read.

**The level is not quotable.** `beat_this.onnx` is `final0`, trained on sixteen
sets including GTZAN, and GTZAN is BeatNet `model_1`'s held-out fold — the
comparison is maximally unfavourable to BeatNet in both directions at once. The
shape survives that because it is a comparison within one model; the height does
not.

**This is an upper bound on the architecture question.** It measures what a
non-causal model *retains* under a causal constraint, not what a causal one
would achieve.

## Agility: the sign flip is real, the knob is not a lever, and no-anchor was misread

`agility_sweep_rwc.json`, answering `eval/PREREGISTERED_agility.md`. All 328 RWC
recordings, both arms, five settings, one scorer, no failures, clean tree at
`2c790e0`. The oracle bump is written once per recording and reused across every
setting, so only the filter differs.

### The registered prediction holds

| arm | shipped | r0.02 | r0.04 | r0.08 | no_anchor |
|---|---:|---:|---:|---:|---:|
| `real` | 0.207 | −0.009 | −0.012 | −0.012 | −0.061 |
| `oracle` | 0.549 | +0.000 | +0.012 | **+0.027** | −0.113 |

The real arm never rises above its own baseline and the oracle arm rises twice,
**on the same corpora**. The sign flip was not an artefact of comparing ballroom
and gtzan against RWC: raising agility helps when the observation is perfect and
does not when it is real.

### And the third registered outcome fired

| corpus | n | real, best raised | oracle, best raised |
|---|---:|---:|---:|
| RWC-Classical | 61 | +0.000 | +0.033 |
| **RWC-Genre** | 102 | **+0.020** | +0.020 |
| RWC-Jazz | 50 | +0.000 | +0.020 |
| RWC-Pop | 100 | **−0.040** | +0.050 |
| RWC royalty-free | 15 | +0.000 | +0.000 |

**On RWC-Genre the real arm rises too**, which the pooled row cannot show. So
agility is not simply unavailable on a noisy observation — it is available on
some material and not on others, and pop is where it is most clearly not. The
pooled statement and the sub-corpus statement are both true and they are not in
conflict.

### The mechanism: agility buys beats and spends the metrical level

| arm | setting | usable | F | coverage | worst wrong octave |
|---|---|---:|---:|---:|---:|
| `real` | shipped | 0.207 | 0.601 | 1.005 | 19.5 s |
| `real` | r0.08 | **0.195** | **0.614** | 1.048 | **20.6 s** |
| `oracle` | shipped | 0.549 | 0.846 | 0.955 | 6.1 s |
| `oracle` | r0.08 | **0.576** | **0.882** | 0.995 | **5.5 s** |

On the real observation a more agile filter measurably **improves the beat
metrics** — F rises 0.601 to 0.614 — and still loses `usable`, because it also
spends a second longer at the wrong level. On a perfect observation both move
the right way at once. That is the trade, and it explains the flip without
appealing to instability in general.

### `bump_no_anchor` was a recall result and it does not survive the verdict

`oracle_activation.json` reported that switching the anchor off *raised* recall
under a perfect observation — 0.560 to 0.648 on classical, 0.838 to 0.879 on
genre — and that reading is what put `no_anchor` in this grid. Through the full
four-condition verdict it is the worst setting tested, on every corpus, and by a
wide margin on jazz (**−0.260**).

The reason is visible in the same row. Oracle arm, shipped → no_anchor:

* recall **rises**, 0.837 → 0.868;
* coverage overshoots to **1.117** — 12% more beats emitted than exist;
* worst wrong-octave time nearly **triples**, 6.1 s → 17.1 s;
* `wrong_octave` climbs from 89.9% to 97.3% of failure reasons.

Removing the anchor buys beats by giving up the level. This is the same lesson
the oracle-recall table needed and did not have, now demonstrated on a knob
rather than argued: **recall is one of four conditions, and a change that
improves it can make the product worse.**

### The answer to the question the sweep was added for

`oracle_activation.py` states it plainly: *"if a knob we already have recovers
the loss, no new decoder is needed, and if it does not, the limit is
structural"*.

It does not recover the loss. The best any raised setting does on the real
observation is **+0.020 on RWC-Genre**, two recordings in 102, and it costs
0.040 to 0.060 on pop. Nothing here is worth adopting and nothing here removes
part of the task. The limit is structural, which is the alternative that
sentence named.

## On full-length pop the front end is nearly the whole problem

`oracle_usable_harmonix.json`, the other half of the table `oracle_usable_rwc.json`
started. All 581 aligned Harmonix recordings, no failures, clean tree at
`9b20dd5`. The script is byte-identical to the one that produced the RWC run —
`git diff 82705c6 9b20dd5` over `oracle_usable.py`, `oracle_activation.py` and
`live_corpus_benchmark.py` is empty — so the two are directly comparable.

| corpus | n | real | oracle | oracle, level forgiven |
|---|---:|---:|---:|---:|
| **Harmonix** | 581 | 0.365 | **0.952** | 0.988 |
| RWC-Pop | 100 | 0.440 | 0.810 | 0.970 |
| RWC royalty-free | 15 | 0.333 | 0.867 | 0.933 |
| RWC-Genre | 102 | 0.137 | 0.569 | 0.735 |
| RWC-Jazz | 50 | 0.100 | 0.520 | 0.700 |
| RWC-Classical | 61 | 0.000 | 0.033 | 0.164 |
| RWC, all | 328 | 0.207 | 0.549 | 0.704 |

**A perfect observation takes Harmonix from 36.5% usable to 95.2%.** That is the
largest figure anywhere in this repository, and it is on the corpus that looks
most like the product's likely material: full-length popular music rather than
thirty-second excerpts.

### What the observation fixes, and what it does not

| | real | oracle |
|---|---:|---:|
| p70 | 0.798 | 0.973 |
| r70 | 0.807 | 0.993 |
| recordings failing | 369 | **28** |
| of those, `wrong_beats` | 52.6% | **absent** |
| of those, `too_few_beats` | 55.8% | 17.9% |
| of those, `wrong_octave` | 85.6% | 96.4% |

Precision failures do not merely shrink, they **disappear**: not one recording
fails on `wrong_beats` under the oracle. Recall failures fall from 55.8% of
failures to 17.9%. What is left is the metrical level, and almost nothing else:

    21  wrong_octave alone
     5  too_few_beats + wrong_octave
     1  slow_acquisition + wrong_octave
     1  slow_acquisition

**21 of 581 recordings — 3.6% — fail on the level and on nothing else.**

### This does not contradict "recall is the dominant survivor"

The octave-ceiling section found `too_few_beats` in 84.8% of Harmonix's
surviving failures and concluded recall was the binding constraint. Both hold,
because they answer different questions. Forgiving the *level* while keeping the
*real* observation leaves recall broken. Fixing the *observation* fixes recall
and leaves the level. The lever is the front end; the residue is the octave.

### Two things a reader must carry with these numbers

**They are sampled at 50 Hz.** `oracle_usable.py` passes `--live-sample-hz 50`,
so the real arm reads 0.365 — which is the 36.49% the acquisition section
measured at 50 Hz, not the 30.98% the 1 Hz baselines report. The octave-ceiling
table above (31.0% → 51.3%) is a 1 Hz table and must not be differenced against
this one.

**The oracle bump is equal-height pulses on every beat**, so it removes the
amplitude difference that tells a level from its double. Some of that 3.6%
residual is the instrument rather than the tracker, exactly as the RWC section
records. The accented-oracle control it asked for is now worth more, not less:
it is the only way to learn whether the last 3.6% is real.

## S0: recurrent state carries bar-level evidence

The preregistered reset-horizon experiment is preserved byte-for-byte as
`s0_reset_gtzan_harmonix_20260811.raw.json`; the independent calculation and
method review is `S0_RESET_REVIEW_20260811.md`.

S0 is **positive**. R∞−R2 bar-phase F1 is `+0.158 [0.136, 0.180]` on GTZAN and
`+0.237 [0.217, 0.258]` on Harmonix. Both lower bounds exceed the registered
`0.05` margin, and every adjacent reset-horizon comparison passes the registered
monotonicity rule. This promotes S1 stateful block training to an ablation over
A2–A4; it is not itself evidence about a trained S1 model or a locked test.

The review records one technical exclusion and a non-binding output defect:
six unscorable GTZAN downbeat values made the raw secondary aggregate `NaN`.
Neither enters the primary verdict. The raw artifact remains unchanged; future
S0 output uses strict JSON and reports finite secondary support explicitly.

## A second documented negative: repaired sparse peak front end

`peak_front_end.json`, produced by `eval.peak_front_end` at clean commit
`c67466d`, supersedes the withdrawn run in `3b2fb9c`. The repaired run regenerates
all ten feature dumps, hashes the binary, audio, annotations, dumps and alignment
artifact, and scores each clean/room pair on one shared time interval and one
shared set of reference beats.

The peak map is built separately on the 136 filterbank bands and 136 positive
differences. Channels merge only after picking, spend one refractory budget,
and resolve all equal maxima by earliest frame then lowest band. Parameters are
selected leave-one-track-out.

**Under the registered ratio calculation, conditions 1 and 2 formally pass.
Condition 3 fails under both its strict and mean readings.**

| held out | peaks degradation | dense degradation | peaks top-N | dense top-N | peaks chance |
|---|---:|---:|---:|---:|---:|
| `0116_goodies` | **-0.0417** | 0.1409 | 0.178 | 0.188 | **0.277** |
| `0132_iceicebaby` | 0.0833 | **0.0624** | 0.386 | 0.614 | 0.221 |
| `0466_onthedarkside` | **0.0333** | 0.0928 | 0.492 | 0.531 | 0.302 |
| `0707_halfwaygone` | **-0.0250** | 0.1408 | 0.348 | 0.442 | 0.191 |
| `0837_nottonight` | **-0.0143** | 0.0834 | 0.315 | 0.563 | 0.169 |
| **mean** | **0.0071** | 0.1040 | **0.344** | 0.468 | |

Conditions 1 and 2 pass only under the registered ratio calculation; that pass
must not be cited as evidence that the peak signal is robust. The median
on-beat novelty falls in the room on all five tracks (`4 -> 3`, `6 -> 4`,
`5 -> 3`, `5 -> 4`, `7 -> 5`). Three folds show negative degradation only
because their already-quantised floor falls faster than the peak. Consequently,
the mean `0.0071` is a readout artifact, not an estimate of near-perfect room
robustness, and is not a quotable result. The selected peak signal also has
worse beat top-N than dense on every track, and `0116_goodies` is below its own
signal-specific shuffled baseline. Emptying the gaps by removing evidence of
the beats is still not progress.

### The null holds under all three collapse families

Each family was selected and judged independently, as the registered null
requires:

| family | tracks improved | degradation | top-N vs dense 0.468 | result |
|---|---:|---:|---:|---|
| `count` | 2/5 | 0.1038 | 0.475 | fails conditions 1, 2 and strict top-N |
| `weighted` | 5/5 | 0.0404 | 0.369 | fails top-N |
| `novelty` | 4/5 | 0.0071 | 0.344 | fails top-N |

The count mean is slightly above dense, but condition 3 binds per track and it
also fails its own chance gate on at least one track. The symmetric upper bound
also fails: it improves only three tracks and scores top-N 0.412 against 0.468.
No causal pooled or family fold now has an identical clean/room ratio, so the
negative no longer rests on the quantised-median defect seen in the withdrawn
run.

The historical caveat remains: the strict reading of condition 3 was adopted
after a smoke run exposed an ambiguity in the wording, so it is not itself
preregistered. That ambiguity does not decide this result because the mean
reading fails too.

## A documented negative: adaptive whitening in the room

`whitening_room.json`, produced by `eval/whitening_room.py`. Five matched
Harmonix clean/room pairs, 30 runs in total, commit `3dba708`, clean tree. The
artifact carries SHA-256 for the binary, ten audio files and five annotation
files.

The endpoint is the ratio between the median ODF floor in the middle third of
inter-beat gaps and the median peak within 70 ms of an annotated beat. Lower is
better.

| condition | whitening off | shipped 0.5 | full 1.0 |
|---|---:|---:|---:|
| clean | 0.1886 | 0.1946 | 0.1931 |
| room | **0.3405** | 0.3627 | 0.3994 |

Disabling whitening beats the shipped exponent on all five room captures;
full whitening is worse than shipped on four of five. From off to full, the
room peak loses 48.9% while the floor loses only 37.3%. The running per-band
denominator follows the reverberant tail and compresses the next beat more than
the smear it was meant to remove. This retires adaptive whitening as the fix
for room gap-filling; it does not test sparse time-frequency peaks, which use
no level-following denominator.

## The baseline every later arm is measured against

`live_baseline_gtzan_family.json`, `live_baseline_rwc.json`,
`live_baseline_harmonix.json`. Commit `4422afc`, clean tree, nothing dropped
(1914 of 1915, 328 of 328, 581 of 581). The shipped configuration: fold 1,
`anchor_width_octaves` 0.02, the core's own front end.

```bash
research/.venv/Scripts/python.exe -m eval.live_corpus_benchmark --mode model --model models/beatnet_model_1.ttw --workers 8 --output results/live_baseline_gtzan_family.json
```

with `--manifest music/rwc2/manifest.csv --music music/rwc2` for RWC and
`--corpora harmonix` for Harmonix.

| corpus | n | no episode >4 s | usable | strict | correct time | longest run | settle P50/P90 | sw / 5 min | never settled | F |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ballroom¹ | 698 | 78.1% | 60.9% | 58.2% | 80.8% | 24 s | 7.0 / 13.6 | 9.14 | 10.5% | 0.820 |
| GTZAN | 999 | 67.9% | 44.5% | 43.6% | 67.7% | 23 s | 5.0 / 14.0 | 5.34 | 24.0% | 0.685 |
| SMC | 217 | 28.1% | 3.2% | 3.2% | 13.9% | 0 s | 12.0 / 31.0 | 3.82 | 80.2% | 0.228 |
| RWC-Pop | 100 | 47.0% | 39.0% | 38.0% | 81.0% | 147 s | 7.0 / 32.5 | 5.74 | 4.0% | 0.799 |
| RWC-Genre | 102 | 19.6% | 12.7% | 12.7% | 55.1% | 65 s | 8.0 / 66.8 | 4.62 | 22.5% | 0.583 |
| RWC-Jazz | 50 | 16.0% | 8.0% | 8.0% | 49.5% | 30 s | 15.0 / 63.4 | 6.27 | 14.0% | 0.539 |
| RWC-Classical | 61 | 1.6% | 0.0% | 0.0% | 20.2% | 7 s | 31.0 / 204.8 | 6.24 | 39.3% | 0.352 |
| **Harmonix** | 581 | **41.5%** | **31.0%** | **26.2%** | **77.5%** | 114 s | 8.0 / 36.6 | 4.21 | 4.5% | 0.795 |

¹ in fold 1's training set — not quotable as performance, present only because
the GTZAN-family run produces it.

**Average correctness is not the binding constraint, and has not been for some
time.** On Harmonix the tracker is right for 77.5% of the time after warm-up and
usable on 31.0% of recordings; on RWC-Pop, 81.0% against 39.0%. Those describe
the same runs. The reconciliation is in the same table: the median longest
correct run is 114 seconds, and 58.5% of Harmonix has at least one slip to the
wrong level lasting more than four seconds. A recording that is right for 95% of
its length fails on the other 5% if that 5% is contiguous. So a target of
"raise correct time above 70%" would have been asking for a number that already
passes by seven points.

`no_wrong_level_episode_fraction` is therefore the primary endpoint from here,
and the target table is written around episode-freeness rather than averages.

Three denominators are reported for correct time and they are not
interchangeable — the column above is the mean over recordings. On Harmonix the
three read 77.5% (mean over recordings), 76.8% (pooled over seconds) and 82.1%
(over *locked* time only, which is the old `active_state_shares.same`). The last
is the flattering one, because silence leaves its own denominator; a plan was
recently built around a `64.6%` whose denominator nobody could name.

SMC is not a hard corpus so much as one the tracker never starts on: 80.2% never
settle and the median longest correct run is zero seconds. Its oracle ceiling is
4.1%, so it has no resolution to lend any comparison.

## The pre-registered test: does averaging the three folds hold up out of sample

`beatnet_ensemble_harmonix.json`. 581 full-length recordings, `attempted 581,
dropped 0`, commit `e6cf8bd`, clean tree. The protocol and the four predictions
were fixed in `eval/PREREGISTERED_harmonix_ensemble.md` before the corpus was
looked at; primary endpoint `usable_strict`, primary comparison mean against
fold 1, α 0.05 uncorrected because the hypothesis was fixed in advance.

| arm | usable | strict | any level | F | CMLt |
|---|---|---|---|---|---|
| fold 1 — ships today | 31.7% | 27.5% | 52.7% | 0.8027 | 0.6911 |
| fold 2 | 31.2% | 25.8% | 51.5% | 0.7970 | 0.7008 |
| fold 3 | 32.5% | 25.6% | 52.7% | 0.7872 | 0.6809 |
| **mean** | **38.7%** | **33.0%** | **60.2%** | **0.8445** | **0.7404** |
| max | 28.6% | 22.2% | 41.1% | 0.7564 | 0.6239 |

Every comparison the mean makes is significant after Holm correction over all
eight:

| the mean against | criterion | won | lost | p |
|---|---|---|---|---|
| max | strictly | 72 | 9 | <1e-6 |
| max | usable | 79 | 20 | <1e-6 |
| fold 2 | strictly | 59 | 17 | 1e-6 |
| fold 3 | strictly | 62 | 19 | 2e-6 |
| fold 2 | usable | 70 | 26 | 8e-6 |
| fold 1 | usable | 69 | 28 | 3.8e-5 |
| **fold 1** | **strictly (primary)** | **54** | **22** | **3.1e-4** |
| fold 3 | usable | 67 | 31 | 3.6e-4 |

**Two of the four predictions were wrong**, both because the ensemble did better
than expected:

| | prediction | result | |
|---|---|---|---|
| P1 (primary) | mean beats fold 1 on strict, p<0.05 | p = 3.1e-4 | ✅ |
| P2 | margin smaller than RWC's 5.3 pts | 5.5 pts | ❌ |
| P3 | mean strict in 30–50% | 33.0% | ✅ |
| P4 | mean does not beat fold 3 | p = 2e-6 | ❌ |

P4's failure retires a claim: **"fold 1 is the weakest" does not replicate.** On
RWC the folds spread 14.7 / 18.2 / 18.7; here they sit inside 1.3 points with
fold 1 in the middle. That ranking was corpus-specific noise. What replicates,
and more strongly out of sample, is that the mean beats all of them — and since
there is no best fold to pick, no corpus need be spent picking one.

P2's failure retires a worry rather than a claim. The margin was expected to
shrink because RWC had chosen the width; it grew from 5.3 to 5.5 points. The
premise was wrong: a width chosen on RWC moves every arm together, so it biases
the absolute level and not a fold-against-mean contrast.

### Where the remaining distance is

Same run, same best configuration, why the 581 recordings fail — shares of the
whole corpus, so they overlap:

| | mean | fold 1 |
|---|---|---|
| wrong metrical level over 4 s | **49.4%** | 59.2% |
| wrong beats (precision) | 24.1% | 32.9% |
| too few beats (recall) | 24.1% | 31.7% |
| slow to acquire | 17.4% | 15.0% |

The level is twice the next failure, and forgiving it outright is worth
**21.5 points** (38.7% → 60.2%). See `core/src/tracking/live.hpp` for why the
next thing to try is giving `LiveTracker` the downbeat channel it currently
discards.

## The three BeatNet folds and their average, on RWC

`beatnet_ensemble_rwc.json`, produced by `eval/beatnet_ensemble.py`. 328
full-length recordings, `anchor_width_octaves` 0.02.

BeatNet publishes three checkpoints, each withholding a different corpus. Only
fold 1 had ever been measured here, for no better reason than that it was
fetched first.

Run natively, through `--live-model`, which is what would ship:

| fold | usable | strict | any level | F |
|---|---|---|---|---|
| 1 — ships today | 14.9% | 14.7% | 24.6% | 0.6015 |
| 2 | 18.1% | 16.9% | 28.8% | 0.6140 |
| 3 | 18.7% | 16.2% | 27.4% | 0.6033 |

Every arm through one seam, `--live-activation`, so the mean is compared against
the folds on the same code path rather than across two. Each fold lands within
0.4 points of its native run above, which is the control that makes the last two
rows readable:

| arm | usable | strict | any level | F | CMLt |
|---|---|---|---|---|---|
| fold 1 | 14.7% | 13.9% | 24.6% | 0.6127 | 0.4786 |
| fold 2 | 18.2% | 16.2% | 29.3% | 0.6238 | 0.4776 |
| fold 3 | 18.7% | 16.4% | 28.9% | 0.6120 | 0.4737 |
| **mean** | **20.6%** | **19.2%** | **33.7%** | **0.6499** | **0.5100** |
| max | 15.2% | 14.4% | 21.9% | 0.5899 | 0.4286 |

Per corpus, the mean is ahead on all three that reach the macro minimum —
genre 20.6% against the best fold's 19.6%, jazz 18.0 against 16.0, pop 44.0
against 41.0 — so it is not one corpus carrying the average. Classical is 0.0%
for every arm.

### What the rate table cannot say

Two rates two points apart over 328 recordings can be six tracks moving or forty
moving both ways. Paired over recordings, exact two-sided sign test, Holm-
corrected over the whole family of eight the harness runs:

| the mean against | criterion | won | lost | p | corrected |
|---|---|---|---|---|---|
| fold 1 | usable | 25 | 7 | .0021 | **.0168** |
| fold 1 | strictly | 25 | 9 | .0090 | .0633 |
| max | usable | 25 | 9 | .0090 | .0633 |
| max | strictly | 23 | 9 | .0201 | .1003 |
| fold 3 | strictly | 18 | 9 | .1221 | .4883 |
| fold 2 | strictly | 19 | 10 | .1360 | .4883 |
| fold 2 | usable | 19 | 12 | .2810 | .5621 |
| fold 3 | usable | 18 | 12 | .3616 | .5621 |

One row is established. **The mean beats fold 1 on the headline criterion**, and
that is what shipping fold 1 costs. The same comparison read strictly does not
survive the correction, at .0633; an earlier revision of `live.hpp` claimed it
did by quoting the loose column's correction for both. That the mean beats the
*best* single fold is not established either — 18 against 12 is churn with a
favourable sign. Folds 2 and 3 are indistinguishable from each other (+17 −16,
p 1.00 uncorrected). `max` is worse than the mean, so this is not "any pooling
helps": what a mean suppresses and a max keeps is one fold being confident and
wrong.

Recompute any of this without re-measuring:

```bash
research/.venv/Scripts/python.exe -m eval.beatnet_ensemble --from research/results/beatnet_ensemble_rwc.json
```

### Why not simply ship the best fold

Each fold withholds a *different* one of BeatNet's five training corpora — 1 →
GTZAN, 2 → Ballroom, 3 → Rock Corpus — so on any of those five the folds are not
comparable, because each has a different subset memorised. That leaves RWC and
SMC as the only corpora equally unseen by all three, and SMC has no resolution.
Choosing a fold on RWC would spend RWC on that choice.

The honest position is that RWC has *already* been spent, on the width and on
taking the mean seriously, and neither the mean nor any fold can be confirmed
there now. That is what `eval/PREREGISTERED_harmonix_ensemble.md` exists to fix.

## The pre-registered test: does the core reproduce it, and at what cost

`ensemble_in_core_{harmonix,rwc,smc}.json` against
`fold1_in_core_{harmonix,rwc,smc}.json`, verdict in
`ensemble_in_core_verdict.json`, produced by `eval/ensemble_in_core.py`. Six
arms, commit `fa781bc`, `tree_clean` true on all six, nothing dropped (581 of
581 Harmonix, 328 of 328 RWC, 217 of 217 SMC). Protocol and predictions were
fixed in `eval/PREREGISTERED_ensemble_in_core.md` before `EnsembleMean` existed.

The seam experiment above handed the tracker a pre-computed activation. This
asks the different question: **does the core, running three networks itself over
one shared front end, reproduce that gain** — and is what it costs worth what it
buys.

Read the reproduction first, because it is what makes the rest mean anything.
Every fold-1 arm reproduced the `4422afc` baselines **exactly**, to the last
printed digit, on all three corpora. The harness is deterministic and averaging
did not disturb the single-checkpoint path it shares code with.

### The six gates

| Harmonix | fold 1 | ensemble | required | |
|---|---:|---:|---:|---|
| no wrong-level episode >4 s | 41.5% | **48.2%** | ≥ 46.5%, p<.05 | ✅ |
| usable, strictly | 26.2% | 28.9% | ≥ 30% | ❌ |
| correct time (eligible, mean) | 77.5% | 79.0% | ≥ 75% | ✅ |
| switches / eligible 5 min | 4.21 | 4.46 | not above baseline | ❌ |
| settle P90 | 36.61 s | 36.81 s | not above baseline | ❌ |
| beat F | 0.7953 | **0.8300** | ≥ 0.785 | ✅ |

### Paired over recordings, Holm-corrected over all six comparisons

| corpus | endpoint | n | fold 1 | ensemble | won | lost | p | p Holm |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| harmonix | no wrong-level episode >4 s | 581 | 41.5% | 48.2% | 70 | 31 | 0.0001 | **0.0008** |
| harmonix | usable, strictly | 581 | 26.2% | 28.9% | 45 | 29 | 0.0805 | 0.2415 |
| rwc | no wrong-level episode >4 s | 328 | 25.3% | 31.1% | 28 | 9 | 0.0026 | **0.0128** |
| rwc | usable, strictly | 328 | 18.0% | 22.3% | 23 | 9 | 0.0201 | 0.0802 |
| smc | no wrong-level episode >4 s | 217 | 28.1% | 25.8% | 26 | 31 | 0.5966 | 1.0000 |
| smc | usable, strictly | 217 | 3.2% | 2.8% | 0 | 1 | 1.0000 | 1.0000 |

The correction is not a formality here. RWC's strict-usability row is p = 0.020
raw and 0.080 corrected, so it is reported as having moved and **not** as having
been shown.

### The five predictions

| | prediction | outcome | |
|---|---|---|---|
| P1 | episode gate cleared on Harmonix, ≥46.5%, p<.05 | 48.2%, p_holm 0.0008 | ✅ |
| P2 | episode gain larger than the strict-usability gain | +6.7 against +2.7 pts | ✅ |
| P3 | RWC-Pop the same direction, by less than Harmonix | +5.0 against +6.7 pts | ✅ |
| P4 | SMC does not improve | −2.3 pts, p_holm 1.0 | ✅ |
| P5 | the core within 2 points of the seam | 48.2% against ~51% | ❌ |

**P5's miss is not the bug it was written to catch.** It said a discrepancy over
two points means the shared front end or the per-frame averaging is not doing
what the offline average did. The averaging is not at fault: the core's averaged
activation agrees with the mean of three separately dumped activations to 8e-6,
while the folds themselves differ by up to 0.99 on the same file. What is left
is the front end underneath, and this file already records that the two paths
differ by about a point. The core reproduces roughly half the seam's gain on
strict usability, +2.7 against +5.5, and that is a property of the ensemble on
the core's front end rather than of the arithmetic.

### The verdict: effect confirmed, adoption not approved

**The effect is real.** Episodes fall on Harmonix and again on RWC, both
surviving correction, and beat F rises 3.5 points. Averaging the folds does
what it was adopted to do.

**Adoption is not approved, because three acceptance gates failed** — strict
usability 28.9% against a 30% bound, switches 4.46 against 4.21, settle P90
36.81 s against 36.61 s. The table those come from is headed "to accept", and a
failed acceptance gate means the thing is not accepted. The separate "what
would sink this" list was hit by nothing, and an earlier version of this section
presented the two readings as an open disagreement; that was wrong. A shorter
list of ways to fail outright cannot retire the gates that were written to
decide the question, and reading it as if it could is exactly the move
pre-registration exists to prevent.

What the "what would sink this" list being clean does mean is narrower and
still worth stating: nothing here disqualifies the approach, so the gates are
worth another attempt rather than the idea being finished.

**The two failed cost gates change sign by corpus.** Switches per five minutes
*fell* on RWC-Pop (5.74 → 5.07), RWC-Classical (6.24 → 3.97) and
RWC-Royalty-Free (5.48 → 4.51), and rose only on Harmonix, RWC-Genre and
RWC-Jazz. A cost that changes sign with the material is not the cost that gate
was written to catch, and "episodes bought with churn" is not supported here as
a general claim.

**None of this is a decision to ship, and the pre-registration says so.** Real-
time factor with three networks on the target phone is out of its scope, and if
three networks do not fit the CPU budget the corpus verdict is moot. That is the
cheapest measurement that can close the question, and it is worth taking before
paying the adoption price — GTZAN and Ballroom retired permanently as evaluation
corpora, 1,697 of the 2,760 annotated recordings here.

The whole protocol re-runs as one command:

```bash
python -m eval.ensemble_in_core --family
```

## The anchor width sweep

`live_usable_width*.json` and `live_usable_rwc_width*.json`. The table and the
reasoning live beside the constant, in `core/src/tracking/live.hpp` at
`anchor_width_octaves`, because that is where someone changing it will look.

## Can a wrong level be seen coming: a documented negative, and an accident

`phase_instability_{rwcpop,harmonix}.json`, from `eval/phase_instability.py`,
where the tables and the reasoning live. The question was whether the settled
phase relationship between the low and high ODF bands comes apart *before* the
tracker slips to the wrong metrical level. RWC-Pop chose the threshold, Harmonix
never chose anything.

Harmonix is the **threshold-transfer corpus, not a held-out one** — it was
already spent on the seam experiment above, and calling it held out would claim
more than it carries.

**It does not.** With the threshold carried across, the phase feature warns of
16.3% of every episode over four seconds — the diagonal. It is not better than
a plain fall in coherence, which leads it on both corpora, and it is one of
only two signals here that cannot even see every episode: no settled phase ever
forms on 10% of them. The mechanism is in the same file — a single band's phase
mostly fails the Rayleigh threshold the core already uses to decide whether a
phase means anything, so there is little reliable relationship there to come
apart.

**What the controls turned up instead is worth more than the hypothesis was.**
`live_anchor_margin`, which the live path computes every frame and uses for
nothing else, warns of **85.9% of every wrong-level episode one to four seconds
before it starts**, at a threshold chosen on RWC-Pop and carried to Harmonix as
a number, with 16.9% of correct locked frames above it. It sees all 1,063
episodes, so that rate has no hidden denominator. Anticipatory, not concurrent:
0.895 AUC on the window ending a second before the onset against 0.932 on the
transition itself.

**That 16.9% is not a cost and must not be quoted as one.** It is the share of
correct locked frames above the threshold. What a gate costs depends on what
the gate does, and freezing the octave while leaving tempo and phase free is
nearly free on a frame where the octave was not going to move. Only replaying
the tracker under the policy turns that column into a cost — and a tracker that
abstains spends no time at the wrong level, so the episode endpoint can always
be improved by saying less. Anything built on this is scored on locked time
kept as well as on episodes avoided.

An earlier version of this section quoted 85.3% / 18.3% from an evaluator that
scored every signal on the *phase* feature's availability, which silently made
the denominator 996 of 1,063 episodes. The numbers above are from the corrected
one; `tests/test_phase_instability.py` pins the difference.

## Acting on that warning: the octave freeze, measured

`arm_{baseline,clear,freeze,abstain}.json` with their per-track files. Four arms
of `eval/PREREGISTERED_octave_freeze.md`, Harmonix, 581 of 581 on each, commit
`a2c18eb`, `tree_clean` true on all four. Shipped fold 1 throughout, τ = 0.5916
carried from RWC-Pop as a number.

| Harmonix | episode-free | strict | correct time | sw / 5 min | settle P90 | F |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 41.48% | 26.16% | 77.54% | 4.21 | 36.61 s | 0.7953 |
| clear | 30.64% | 18.07% | 74.61% | 7.12 | 51.71 s | 0.7798 |
| **freeze** | **41.82%** | **26.85%** | **77.87%** | **3.81** | **38.61 s** | **0.7965** |
| abstain | 84.17% | 18.93% | 64.74% | 0.71 | 50.91 s | 0.6979 |

Paired against baseline, per recording:

| | won | lost | p |
|---|---:|---:|---:|
| freeze, episode-free (**primary**) | 17 | 15 | **0.86** |
| freeze, usable strictly | 7 | 3 | 0.34 |
| clear, episode-free | 17 | 80 | <1e-4 |
| abstain, episode-free | 248 | 0 | <1e-4 |

**Adoption not approved. The freeze is inert on the endpoint it was built for.**
41.82% against a 46.5% bound, and a sign test that could hardly be more null.

**Five of the six predictions held; the primary did not.** The freeze beats
`clear` by eleven points (P2), `clear` at this τ is worse than baseline on F as
its older measurements predicted (P3), `abstain` takes the highest episode-free
and the lowest correct time and fails the correct-time gate (P4), F moves by
0.0012 (P5), and the switch rate falls, 4.21 → 3.81 (P6).

**So the policy did act, and the episodes did not care.** P6 is the important
one: switches fell by a tenth, F did not move, and `clear` at the same trigger
was catastrophic — the arm is demonstrably doing what it is described as doing,
to the right recordings, at the right moments. The episode rate still did not
move. Whatever makes a wrong-level episode on this corpus, it is not an anchor
switching octave while the estimator is unsure.

**A signal that predicts is not a policy that helps, and this is the cleanest
demonstration of it here.** The same `live_anchor_margin` separates episodes at
0.895 AUC one to four seconds ahead. Acting on exactly that warning, at exactly
that threshold, changes nothing. The prediction is real and the lever was the
wrong one.

**`abstain` is why the endpoint needs its guard.** 248 recordings better and
none worse, to 84.17% episode-free — by saying nothing on more than half the
polls, at a cost of thirteen points of correct time and ten of F. It was never a
candidate, and it is the measured size of what silence buys on this metric.

## An accurate bar period has strong leverage; reading one off BeatNet is unproven

`{hx,gz}_{baseline,barrate,oracle}.json` with their per-track files. Three arms
of `eval/PREREGISTERED_downbeat_channel.md`, commit `dce26bb`, `tree_clean` true
on all six, 581 of 581 Harmonix and 999 of 999 GTZAN. Shipped fold 1 throughout.

`bar-rate` estimates the bar period from BeatNet's downbeat head and uses it to
pick the beat octave. `oracle-bar` is the same decision rule handed the
annotated bar length — a bound, never a mode, since nothing in a room knows the
bar in advance.

| Harmonix | episode-free | strict | correct time | sw / 5 min | settle P90 | F |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 41.48% | 26.16% | 77.54% | 4.21 | 36.61 s | 0.7953 |
| **bar-rate** | **41.48%** | 25.82% | 78.35% | 4.69 | 35.02 s | 0.7929 |
| oracle-bar | **60.59%** | 33.56% | 84.83% | 1.19 | 23.01 s | 0.7833 |

| GTZAN | episode-free | strict | correct time | sw / 5 min | settle P90 | F |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 67.87% | 43.64% | 67.74% | 5.34 | 14.0 s | 0.6854 |
| bar-rate | 68.37% | 43.54% | 67.87% | 5.55 | 13.0 s | 0.6845 |
| oracle-bar | 76.18% | 44.94% | 72.93% | 2.98 | 12.0 s | 0.6759 |

**Adoption not approved: `bar-rate` is exactly baseline on the primary
endpoint.** 41.48% against 41.48%, and a paired sign test of 10 won to 10 lost,
p = 1.0000. Not "no significant difference" — the same number.

### The diagnosis, which is why the oracle arm was worth its runtime

Both arms fire on almost exactly the same recordings:

| Harmonix | recordings whose tempo it changed | episode-free won | lost | p |
|---|---:|---:|---:|---:|
| bar-rate | 247 of 581 | 10 | 10 | 1.0000 |
| oracle-bar | 243 of 581 | **114** | **3** | <1e-4 |

The decision rule is right, the firing rate is right, and **the estimated bar
period is no better than a coin about which octave to take.** Handed the true
bar length instead, the identical rule wins 114 recordings against 3.

### What this does and does not license, stated carefully

**`oracle-bar` never touches BeatNet's downbeat output.** It reads the bar
length from the annotation. So what these six runs establish is:

> An accurate bar period has strong leverage on the octave — 19.1 points of
> episode-freeness on Harmonix, 8.3 on GTZAN — and one generic autocorrelation
> estimator failed to supply one.

They do **not** establish that the downbeat channel carries recoverable bar
information. Two possibilities remain conflated and this design cannot separate
them: BeatNet's downbeat output may be uninformative, or `ActivationTempo` may
be the wrong way to read it. The matching firing rates do not help — two arms
can fire on the same recordings while disagreeing about the period on every one
of them, which is exactly what 10-against-10 versus 114-against-3 looks like.

An earlier version of this section was headed "the evidence works, the estimator
over it does not", and the commit that added it claimed "the downbeat channel
decides the octave". Both overclaimed: the oracle is silent about the channel.

The question is now its own experiment — see
`eval/PREREGISTERED_downbeat_audit.md`, which asks whether a bar period can be
recovered from the raw beat and downbeat activations at all, before any further
live policy is written.

### The predictions

| | prediction | outcome | |
|---|---|---|---|
| P1 | `bar-rate` clears 46.5%, p<.05 | 41.48%, p = 1.0 | ❌ |
| P2 | — | retired before the run; true by construction, see the pre-registration's deviations | — |
| P3 | `oracle-bar` clears 55% | 60.59% | ✅ |
| P4 | `bar-rate` recovers a third of the way to the oracle | recovers none of it | ❌ |
| P5 | beat F moves under a point | bar-rate −0.24; oracle −1.20 | ⚠ |
| P6 | GTZAN moves the same way | +0.50 against +0.00 | ✅ |

P5 is flagged rather than passed: the oracle gives up 1.2 points of F for its
19.1 of episodes. That is the shape this project has taken before — a recording
that crosses the usable threshold is worth more than one that goes from 0.79 to
0.82 — but it is a cost and not a rounding error, and any successor to the
estimator inherits it.

P6 passes on direction and means little on size, and the per-track counts say
why: `bar-rate` fires on 95 of 999 GTZAN excerpts against 247 of 581 Harmonix
songs. The bar estimator needs a twelve-second window before it answers at all,
which is most of a thirty-second excerpt.

### What this leaves

Not "replace the estimator" — that assumes the answer to the question above.
What is open is whether the bar period is recoverable from the model's own
outputs at all, and the next experiment is the smallest one that closes it: an
offline audit reading the downbeat probability **at the predicted beat
positions** rather than autocorrelating it, since the downbeat head answers
"which of these beats starts a bar", not "how slow is the bar".

No further live policy until that audit reports.

## The downbeat audit: the metre is there, the octave is not

`audit_{gtzan,harmonix}.json`, from `eval/downbeat_audit.py`, answering
`eval/PREREGISTERED_downbeat_audit.md`. Offline, no live core involved: read
BeatNet's downbeat probability at each beat of a grid and score, over every
metre in {2, 3, 4, 6} and every bar phase, the contrast between the beats that
would be downbeats and the beats that would not. Then score the same grid
**doubled** and ask which one the evidence prefers.

**What was run is not what was registered.** Three deviations, none recorded
before publishing, all found on re-reading the pre-registration against the
code:

1. **Annotated beat positions, not predicted ones.** The pre-registration says
   "take the predicted beat positions" twice; `audit_one` calls
   `load_reference_beats`. This one favours `beat-sync` — a perfect grid is
   better than the live tracker's — so it does not rescue a failure.
2. **Whole-recording accumulation, not "over the last 2–4 bars".** The README
   originally defended this as a ceiling: a causal decoder seeing two to four
   bars cannot extract more than an offline one seeing all of them. That is
   true of an *optimal* offline decoder and false of this one, which takes a
   global mean and so is diluted by arrangement change, dropouts and a chorus
   whose downbeat is strong against a verse whose downbeat is not. It was a
   deviation rationalised after the fact, not a registered choice.
3. **The `autocorr` arm was never implemented**, so P1 is unmeasured.

Four of the seven named measurements — bar period accuracy, coverage, false
corrections, bars to a stable decision, share of the oracle gap — were not
reported either.

| GTZAN, n = 991 | metre | octave separation |
|---|---:|---:|
| **beat-sync** | **60.8%** [57.7, 63.9] | 76.2% [73.4, 78.8] |
| shuffled | 23.5% [20.9, 26.3] | **84.2%** [81.7, 86.4] |
| beat-as-downbeat | 38.1% [35.1, 41.2] | 23.6% [21.0, 26.4] |

| Harmonix, n = 579 | metre | octave separation |
|---|---:|---:|
| **beat-sync** | **82.9%** [79.6, 85.9] | 79.6% [76.1, 82.8] |
| shuffled | 30.1% [26.3, 34.0] | **84.1%** [80.9, 87.0] |
| beat-as-downbeat | 60.1% [56.0, 64.1] | 7.8% [5.7, 10.3] |

### The metre is carried, decisively

`beat-sync` clears both controls on both corpora — 37 and 53 points over
shuffled, and 23 points over `beat-as-downbeat` on each. That last comparison is
the one that matters, because the beat channel alone reaches 38% and 60%: some
metre accuracy is available from the grid's own periodicity, and the downbeat
channel adds a large amount on top of it.

### The octave is not, and the control is the only reason we know

**`beat-sync` scores 76.2% and 79.6% on octave separation — and shuffled noise
scores 84.2% and 84.1%.** The intervals do not overlap on GTZAN. The signal is
*behind* its own null on both corpora.

Without the control this would have read as a strong result. It is not one, and
the reason the null sits so high is structural: the doubled grid carries twice
as many points, so the maximum over (metre, phase) of a noise contrast is
systematically smaller there, and the comparison tilts toward the shorter grid
before any evidence is consulted. 84% is what that tilt is worth. Nothing in
the downbeat channel beats it.

`beat-as-downbeat` confirms the instrument from the other side: at 23.6% and
7.8% it prefers the *doubled* grid outright, which is exactly what a decoder
finding periodicity in the grid it was handed looks like — the beat channel is
high at every beat, so doubling it manufactures a clean alternation.

### Verdict

**A2 fails: the pre-registration asked for at least 15 points over shuffled and
the result is 8.0 and 4.5 points behind it.** That rejects **this decoder**, and
it is the load-bearing sentence of the whole run.

It does not, on its own, close the head, and an earlier version of this section
said it did. The claim has to be sized to what was measured:

> An unnormalised global contrast score, maximised over (metre, phase), gets no
> octave advantage from the downbeat channel.

rather than "the downbeat channel contains no octave information". The gap
between those two is the tilt described above — the null is not a clean null,
because the two grids are permuted independently and have different lengths, so
the comparison mixes the channel's information with the decoder's geometry. The
tilt does not save the result (A2 fails by a wide margin either way) but it does
bound what the result is about.

A1, A3 and A4 are unmeasured. A1 and A3 need the live path; A4 needs a threshold
this decoder never earned. So **three of four acceptance conditions were never
taken, and the fourth was taken with an unregistered grid and an unregistered
window.** The protocol was not completed, and a verdict on an incomplete
protocol is a verdict on the decoder, not on the direction.

**P3 predicted exactly this** — "the metre comes back and the `P` against `P/2`
decision does not" — for the reason `analysis/downbeat.hpp` already records
about the half bar: a bar phase repeats at both grids, so a wrong octave that
repeats on the period the evidence is accumulated over cannot be broken by
accumulating more of it.

### What survives

Not the octave. But an 82.9% metre read on full-length songs, against a 30.1%
null, is a large amount of unused information about something else the product
gets wrong: the offline downbeat resolver scores 0.417 F on GTZAN with the
built-in cues. That is a lead for bar-line placement, not a proposal, and it is
a different experiment from this one.

## Everything else

`oracle_activation*.json`, `activation_recall.json`, `octave_blame_*.json`,
`timing_irregularity.json`, `tempo_stress.json`, `live_usable_rough*.json`,
`live_usable_no_anchor.json`, `live_usable_split*.json` — arm-versus-arm
experiments, all measured at `anchor_width_octaves` 0.10, which shipped before
2026-08-03. Each is a contrast between two arms at one width, which is what they
are cited for and what they are still worth. None is an absolute level any more.

## The octave veto: the decoder is below chance wherever it acts

`octave_veto_rwc.json`, from `eval/octave_veto_experiment.py rwc`, answering
`eval/PREREGISTERED_octave_veto.md`. RWC, all 328 recordings, shipped fold 1,
commit `b102324`, tree clean. **Harmonix was never opened.**

The unit is the decision point, not the frame and not the recording: when the
live tracker actually proposes moving to another octave, does beat-synchronous
metre evidence correctly allow or veto *that* switch. 1029 proposals on the
baseline arm, 97-98% of them scoreable at every metre, 678 labelled against 346
ambiguous — so the experiment is interpretable and the negative is not an
artefact of unlabelable events.

### A2 fails, and the shape of the failure is the finding

| τ | switches | balanced accuracy | false veto | episode-free |
|---:|---:|---:|---:|---:|
| baseline | 1913 | — | — | 0.2744 |
| 0 | 1367 | **0.4859** | 52.8% | 0.2927 |
| 0.5 | 1627 | **0.4951** | 30.1% | 0.2835 |
| 1 | 1844 | **0.4902** | 9.2% | 0.2805 |
| 1.5 (selected) | 1906 | **0.4998** | 0.6% | 0.2744 |
| shift control | 1913 | 0.5000 | 0.0% | 0.2744 |

Read the first two columns together. **Balanced accuracy is below chance at
every threshold where the decoder acts, and reaches exactly 0.5 only as its
action goes to zero.** The more it does, the worse than chance it is. That is
not a decoder with a weak signal; it is a decoder with none, whose apparent
neutrality at the selected threshold is the neutrality of doing nothing.

A2 required a **15-point** margin over the shift-driven control with the
interval's lower bound above zero. Measured: **−0.0002, 95% CI [−0.0060,
+0.0050]**, p = 1.0, 10 000 cluster-bootstrap resamples over recordings. The
interval is tight enough to exclude anything above half a point.

**A3 passes, and that is not a defence.** §7 selects τ by episode-freeness
subject to A3 and the cost gates, and A3's 5% bound on blocked correct escapes
eliminates every threshold below 1.5 — 52.8%, 30.1%, 9.2% all violate it. What
survives selection is the threshold at which the decoder vetoes 7 switches out
of 1913 and leaves every published number equal to baseline to four decimals.
The constraint that protects correct escapes rules out every setting at which
this decoder does anything at all.

It is also **behind the best matched-cost policy on the endpoint**: `margin_0.3`
reaches 0.2927 episode-freeness against the decoder's 0.2744.

### What the comparison policies show on their own

`total_ban` has the best episode rate of any arm, 0.3293, and buys it by cutting
switches from 1913 to 730 while losing correct locked time, 0.5623 → 0.5286.
That is exactly the trade the matched-cost design exists to expose, and it is
the reason "better than baseline" was never allowed to be the endpoint.

### Verdict

**A2 fails on the development corpus.** By the terms fixed before the run, that
closes the downbeat head for octave correction — permanently and without
reservation. Every objection raised against the previous audit was answered
first: predicted grids, a matched null that shifts one track and resamples both
nested grids from it, real decision points, matched-cost alternatives, a
standardised score whose null does not depend on grid length. The protocol was
executed as written. There is no further document.

Two registered predictions also failed, and both are recorded rather than
dropped. **P2** asked for over 90% sign agreement between `Δ` and `Δ_raw`;
measured 80.7% on 996 events, which says the null subtraction is carrying
weight rather than correcting a bias. **P7** predicted D1 above 5% — the share
of doubling proposals on a committed-correct state where the committed grid is
constant, the mechanism I2's failure exposed. Measured **0 of 170**. That
limitation, registered as the thing most likely to sink A1, never occurred on
real music at all.

### What this leaves

Not the octave. The line that ran from the anchor margin through the octave
freeze, the bar-rate arm, the downbeat audit and now this one is closed: **the
metrical level is not recoverable from BeatNet's own outputs**, by any reading
of them that has been tried, and what remains is a different front end.

The metre survives untouched — 82.9% on full-length songs against a 30.1% null —
and it is evidence about bar-line placement, where the offline resolver scores
0.417 F on GTZAN. A different experiment, and one that must not touch BPM.

## What a perfect octave would actually buy

`octave_ceiling_per_track_{rwc,harmonix}.json`, from
`eval.live_corpus_benchmark --per-track` on the shipped configuration. No new
mechanism, no hypothesis: a re-cut of what the benchmark already computes.

`usable_any_octave` scores each recording at **whichever octave reading came
closest**. It is therefore the exact ceiling on everything the closed octave line
was reaching for — anchor margin, octave freeze, bar rate, downbeat audit,
octave veto. Usable means precision and recall both at or above 0.80 with
acquisition inside the limit.

| corpus | n | usable | at best octave | the octave buys | still fails |
|---|---:|---:|---:|---:|---:|
| RWC-Pop | 100 | 39.0% | 60.0% | +21.0 | **40.0%** |
| Harmonix | 581 | 31.0% | 51.3% | +20.3 | **48.7%** |
| GTZAN | 999 | 44.5% | 49.2% | +4.7 | 50.8% |
| RWC-Genre | 102 | 12.7% | 24.5% | +11.8 | 75.5% |
| RWC-Jazz | 50 | 8.0% | 14.0% | +6.0 | 86.0% |
| **RWC-Classical** | 61 | 0.0% | 0.0% | **+0.0** | **100%** |
| SMC | 217 | 3.2% | 4.1% | +0.9 | 95.9% |

**The 23 points quoted from RWC is the best case, not the typical one.** It is
roughly RWC-Pop's 21. On GTZAN a perfect octave is worth 4.7 points, and on
RWC-Classical it is worth **nothing at all**: not one of those 61 recordings
becomes usable at any reading of the level.

### What survives it

Among recordings that fail at their own best octave — 283 of 581 on Harmonix,
230 of 328 on RWC:

| reason set | Harmonix | RWC |
|---|---:|---:|
| too few beats **and** wrong beats | 44.2% | 63.9% |
| both, plus slow acquisition | 14.8% | 17.8% |
| too few beats alone | 18.7% | 8.7% |
| slow acquisition alone | 13.8% | 3.9% |
| wrong beats alone | 1.1% | 2.6% |

**Recall is the dominant survivor: `too_few_beats` appears in 84.8% of Harmonix's
and 93.5% of RWC's.** Precision follows at 60.4% and 84.3%, and precision alone
is almost nonexistent — 1.1% and 2.6%. The two fail together far more often than
either fails apart.

### What this settles

The metrical level was never the binding constraint on most material. Solving it
perfectly takes Harmonix from 31.0% to 51.3% and leaves half the corpus failing
because the beat grid is simultaneously too sparse and in the wrong places.

So the closing sentence of the octave-veto section above — "what remains is a
different front end" — is right in form and wrong in aim. A front end better at
the **octave** has a 51.3% ceiling on Harmonix and a 0.0% ceiling on classical.
Any successor should be pre-registered against **beat-grid recall**, which is a
different question with different acceptance conditions.

One tractable piece is separable: **13.8% of Harmonix's surviving failures are
slow acquisition alone**, with precision and recall both already good. That is
39 recordings failing on a stopwatch rather than on the tracking, and it is the
one part of this picture that does not need a new observation.

## Acquisition was measured on a grid too coarse to see it

`acquisition_50hz_per_track_harmonix.json` beside
`octave_ceiling_per_track_harmonix.json`. Same binary, same model, same
recordings; the only difference is `--live-sample-hz`, which changes how often
the harness reads the tracker and nothing about the tracker. **Beat counts are
identical on all 581 recordings**, which is what makes the comparison a
measurement question rather than a behavioural one.

`acquired_at` is reconstructed in Python from the polled confidence series, and
every live number in this repository was polled **once a second**. The bar for
`slow_acquisition` is eight seconds. Re-read at 50 Hz:

| | 1 Hz | 50 Hz |
|---|---:|---:|
| Harmonix usable | 30.98% | **36.49%** |
| of the 39 slow-acquisition-only failures, now under 8 s | — | **29** |
| median shift in `acquired_at` on those | — | **−4.74 s** |

**This is not quantisation, and the first diagnosis of it was wrong.** A
one-second grid can misplace a threshold crossing by at most one second; these
move by nearly five, and one by fifteen. The mechanism is aliasing: confidence
fluctuates across the 0.25 threshold, and a once-a-second sampler keeps landing
in the gaps. On `0925_sweetdisposition`, **zero of the six polls between 4 s and
10 s** catch it at 1 Hz and the first catch is at 16.02 s; at 50 Hz, 33 of 258
polls in the same window are over threshold and the first is at 4.18 s.

### Verified against something that needs no sampling at all

The tracker's beat list is exact. On ten of the moved recordings, when the first
beat was actually handed out:

| track | 1 Hz | 50 Hz | first beat |
|---|---:|---:|---:|
| 0099_forgetyou | 9.01 | 4.272 | **4.281** |
| 0132_iceicebaby | 10.01 | 4.133 | **4.443** |
| 0418_inthedark | 12.00 | 4.133 | **4.401** |
| 0344_beautifullife | 8.01 | 4.087 | **4.111** |
| 0925_sweetdisposition | 16.02 | 4.180 | **5.832** |
| 0324_yeah3x | 12.00 | 4.830 | 11.583 |
| 0434_lights | 8.01 | 7.825 | 8.276 |

Eight of ten start playing under the bar. So the 1 Hz figure was wrong by
seconds, and the 50 Hz figure is close but still an approximation — it reports a
confidence crossing, and two of the ten crossed without publishing.

### What this costs and what it implies

Every live result here inherits a `usable_rate` that is too low, by 5.5 points
on Harmonix, for a reason that has nothing to do with the tracker. Comparisons
*between* arms measured the same way are unaffected — the error is common to all
of them — but absolute rates are not, and neither is any claim of the form "the
tracker acquires slowly".

**`acquired_at` should be derived from the beat list rather than from a sampled
confidence series.** The beat list is what a listener hears, it is exact, and it
is independent of how often anything is polled. That changes published numbers
and is a decision rather than a fix, so it is recorded here and not applied.

**Applied beside the headline, 2026-09-25, not instead of it.**
`live_corpus_benchmark.py` now records `first_beat_at` per recording, and
`verdict()` adds a reading, `usable_first_beat`, in which the acquisition clause
is judged on the first emitted beat and every other clause is unchanged. The
summaries carry `usable_rate_first_beat` beside `usable_rate`, the way
`usable_rate_strict` sits beside it. The headline is unchanged, so every number
above stays comparable, and the gap between the two columns is the sampling
error. No corpus has been re-run with it yet, so no figure in this file
quotes it. Replacing the headline is a separate decision, to take once the
column has been seen on all three corpora.

## The causal bar: phase carries, metre cannot be measured here, and the gate fails

`causal_metre_gtzan.json` and `causal_metre_harmonix.json`, from
`eval.causal_metre`, answering the causal arm registered in
`eval/PREREGISTERED_downbeat_audit.md` on 2026-08-08. Commit `676059d`, clean
tree. GTZAN 991 scored of 999 (one corpus defect, `jazz.00054` is not a WAV),
Harmonix 579 of 581, no failures. **All arms published byte-identical beat lists
on every recording**, which is the invariant that makes them comparable: the bar
decision reads a channel nothing else reads and writes nothing back.

The mechanism under test is `44c8c56` — `analysis::resolveMeter` over the last
32 beats the live tracker handed out, re-resolved every beat, inside the
shipping core. The arms differ in one file: the downbeat channel.

### The metre, and why these corpora cannot answer it

| | GTZAN | Harmonix |
|---|---:|---:|
| **always answer 4** | **0.949** | **0.976** |
| `beat_sync` | 0.867 | 0.894 |
| `beat_as_downbeat` | 0.791 | 0.729 |
| `shuffled` | 0.492 | 0.499 |

Restricted to recordings the tracker tracked at the annotated level, which is
what the registration made the answer.

C1 passes on both by 37.5 and 39.5 points, so the decoder is reading structure
and not level. C3 passes, and the causal figure is *above* the whole-recording
audit's 0.608 and 0.829 — which falsifies prediction P5 outright.

**None of that survives the constant.** 690 of 727 restricted GTZAN recordings
and 479 of 491 Harmonix ones are in four, so answering "4" and nothing else
beats the decoder by eight points on both. Off the majority metre there are
**49 recordings in 1218**, and there `beat_sync` scores 0.189 and 0.250 against
`shuffled`'s 0.108 and 0.333. Nothing is distinguishable from anything at those
counts.

That baseline was missing from C1–C3, which were written the same day and
compare only against shuffles and substitutions — both of which a metre prior
clears without deciding anything. The same reading applies backwards: the
original audit's 0.608 was compared against a shuffled 0.235 and never against
the 0.949.

### The phase, which is what the material actually varies

Registered as an addition after the metre result, for a reason stated in the
protocol: the corpus composition that makes metre unanswerable was discovered
in the run. F1 is bar-line agreement at 70 ms over the beats after the metre
settled; the null is the mean over all rotations of the same grid, which is the
exact expectation of a uniformly random bar line.

| | GTZAN F1 | Harmonix F1 |
|---|---:|---:|
| `beat_sync` | **0.522** [0.492, 0.552] | **0.606** [0.581, 0.631] |
| `beat_as_downbeat` | 0.329 [0.305, 0.353] | 0.516 [0.491, 0.541] |
| `random_phase` | 0.209 [0.203, 0.214] | 0.217 [0.212, 0.221] |
| `shuffled` | 0.193 [0.178, 0.208] | 0.207 [0.200, 0.214] |

**The contrast inside a single run is the finding.** Same recordings, same
decoder, same channel: the metre cannot separate from a constant because the
corpus has almost no metre variation, and the phase separates from its own null
by 31.3 and 38.9 points because a bar line has four places to be and the corpus
does not decide which. Both the original audit and the causal metre arm measured
the half of the problem this material holds fixed.

P8 predicted 0.4 to 0.6 and it came in at 0.522 and 0.606.

### Verdict: the flag stays off

The registered condition was "clears `random_phase` by at least 20 points on
both corpora *and* clears `beat_as_downbeat` by at least 10. Failing either
leaves the flag off." The first holds by 31.3 and 38.9. The second holds on
GTZAN at 19.3 and **fails on Harmonix at 9.0**. So the condition fails, and
`bar_tracking` stays off with a documented negative.

**A fact about that control, recorded and not used to overturn the result.**
`ml/beatnet.hpp` computes `beat = p[0] + p[1]` and `downbeat = p[1]`, so the
beat channel *contains* the downbeat channel additively. `beat_as_downbeat` is
therefore not the wrong evidence with the right shape; it is the right evidence
with the rest of the beat channel added to it, and a large gap was never
available. That was knowable from the code before the run and it is a fault in
the 10-point bar rather than a reason to move it now.

**What a clean control would be**, if this is picked up again: `p[0]` alone —
beat-but-not-downbeat — which is `beat − downbeat` and computable from the two
channels already dumped, with no new model pass. It would need its own
registration, precisely because it is being named after a failure.

### What this leaves

The bar mechanism ships, off, tested, and costing nothing. What is now known:

- a causal 32-beat window is **not** the limitation — it beats whole-recording
  reads of the same channel on both corpora;
- the phase signal is real and roughly half of what a perfect bar line would be;
- **GTZAN and Harmonix cannot evaluate a metre decision at all**, and any future
  claim about metre needs a corpus with metre in it;
- the click gate remains untested here, because the harness plays no click, so
  every figure above is an upper bound for a shell with audible output.

## The octave button: measured, not approved, and the range guard is why

`octave_press_rwc.json`, from `eval.octave_press_experiment`, answering
`eval/PREREGISTERED_octave_press.md`. RWC, all 328 recordings, all five
collections, `beatnet_model_1`, commit `4e7902d`, clean tree, no failures,
`NOTICE_SEC = 2.0`, `MAX_PRESSES = 3`, every arm sampled at 50 Hz. **Harmonix was
not opened**: §7 makes transfer conditional on RWC, and RWC did not pass.

| arm | usable | correct share | mean F | presses | refused |
|---|---:|---:|---:|---:|---:|
| baseline | 0.2073 | 0.5623 | 0.6015 | 0 | 0 |
| `press` | 0.2287 | 0.5749 | 0.5402 | 341 | 467 |
| `press_random` | 0.2195 | 0.5328 | 0.5566 | 451 | 357 |
| `press_delayed` | 0.2195 | 0.5860 | 0.5552 | 315 | 487 |

### Every primary fails

| | measured | required | Holm p |
|---|---:|---:|---:|
| **A1** press vs baseline, usable | **+2.1** pts, CI [+0.3, +4.3] | +5.0 | 0.122 |
| **A2** press vs random, usable | **+0.9** pts, CI [+0.0, +2.1] | +4.0 | 0.211 |
| **A3** press vs baseline, share | **+0.013**, CI [−0.017, +0.042] | +0.05 | 0.401 |

**A2 is the one that matters and it is at zero.** Its lower bound is +0.0000.
The registered reason for that arm was that `setOctaveOffset` re-seeds the cloud
and moves the anchor, so any such disturbance perturbs a stuck tracker, and
without a same-times random-direction control the result cannot separate the
judgement from the kick. Measured, the judgement is worth under a point over the
kick.

**Cost gate C1 fails outright.** Mean F falls 0.0615, against a bound of 0.010.
And it falls in *every* press arm — 0.5566 random, 0.5552 delayed — so pressing
damages beat tracking whatever direction it is in.

**C4 passes, and is the reason to trust the rest.** Of 19 recordings the
baseline never had at the wrong level, the listener fired on **zero**. The
arming condition does what §3 says.

### The binding constraint is the BPM range, not the listener

**467 of 808 attempted presses were refused — 57.8%.** By direction: **342 of
them were ×2 and 125 were ÷2.** The filter's range is 40..220 BPM, so ×2 is
unavailable above 110, and a tracker sitting on the eighths of a 120 BPM song is
at 240 and out of reach.

§11 named this in advance: a refusal rate "over 40% of attempted presses" means
"the range guard, not the listener, is the binding constraint. That would not
sink the idea but would redirect the work to the BPM range, which is a different
experiment with different costs." That is where this lands.

It also distorts the control. The arms are matched on press *times*, not on
presses that landed, so `press_random` got 451 accepted presses to `press`'s 341
— a random direction is refused less often, because ÷2 is usually available and
×2 usually is not. A2's margin is measured between arms that pressed a different
number of times, and that is a weakness of the registered design rather than of
the result.

### Predictions

- **P1** wanted over 60% of improving recordings to need one press. 145 of 328
  never pressed; of those that did, 85 pressed once, 38 twice and **60 hit the
  cap of three**. A listener spending its whole budget on a fifth of the corpus
  is not the "one press and it holds" picture the mechanism was built for.
- **P2** predicted refusals would be asymmetric and predominantly ×2. **342
  against 125.** Correct.
- **P3** predicted `press_random` would land *below* baseline rather than level
  with it, because a wrong press is held. Correct share 0.5328 against 0.5623.
  Correct — and it confirms the hold in `602f9ad` works as designed.
- **P5** predicted the realised gain would be under +5.6 points. It is +2.1.
  Correct.

### Verdict

**Adoption not approved.** Three primaries missed, one cost gate failed. The
mechanism stays in the core, off nobody's path, because a person is entitled to
overrule a tracker whether or not it helps on average — but the +21.0 point
ceiling on RWC-Pop is **not** reachable by a button as specified, and must not be
quoted as though it were.

What this redirects to, and what it does not license: the 40..220 BPM range is
now the measured constraint, and widening it is a config change that moves the
tempo prior and the resample clamp under every published number here. That is
its own pre-registration with its own cost gates, and nothing above says it would
work — only that the present result cannot be read as a verdict on the button
until the button is allowed to press.

## The octave button again, with the range moving: better everywhere, still not approved

`octave_press_rwc_shifted.json`, answering the re-run registered in
`eval/PREREGISTERED_octave_press.md` on 2026-08-08. Same 328 RWC recordings,
same gates, same `NOTICE_SEC = 2.0` and `MAX_PRESSES = 3`, 50 Hz. Code at
`9babda2`; the tree reads dirty only because the void run below had left its
output file behind. **Harmonix still not opened.**

`77e7bae` stops the configured 40..220 BPM range outranking a press: the range
and the prior centre move by the user's octave, shifted rather than widened so
that no width anywhere changes.

| arm | usable | correct share | mean F | accepted | refused |
|---|---:|---:|---:|---:|---:|
| baseline | 0.2073 | 0.5624 | 0.6015 | 0 | 0 |
| `press` | 0.2409 | 0.6166 | 0.5717 | 469 | 0 |
| `press_random` | 0.2287 | 0.5082 | 0.5325 | 444 | 25 |
| `press_delayed` | 0.2165 | 0.6085 | 0.5696 | 464 | 2 |

### The gates

| | first run | now | required | verdict |
|---|---:|---:|---:|---|
| **A1** press vs baseline, usable | +2.1 | **+3.35** CI [+1.5, +5.5] | +5.0 | fails |
| **A2** press vs random, usable | +0.9 | **+1.22** CI [+0.00, +2.74] | +4.0 | fails |
| **A3** press vs baseline, share | +0.013 | **+0.054** CI [+0.024, +0.085] | +0.05 | **passes** |
| **C1** mean F | −0.0615 | **−0.0298** | ≤0.010 | fails |
| **C4** presses on clean recordings | 0 | **0** | 0 | passes |

Holm over the registered family: A1 0.000, A3 0.0016, A2 0.129.

**The change did exactly what it was supposed to.** Refusals went from 57.8% to
**0.0%** — 469 attempts, none refused, P9 confirmed outright. The accepted-press
gap between `press` and `press_random` fell to 5.3%, under the 10% bar, so A2 is
no longer confounded by the arms doing different amounts of work. And the damage
per press dropped: mean F fell 0.0298 where it fell 0.0615 before, on *more*
accepted presses — because a press now lands where the cloud can live instead of
being scaled into a clamp.

**A2 is still the finding, and it is still at zero.** Its lower bound is exactly
+0.0000. With the guard gone, matched press counts and a control that can now do
real damage, pressing in the *right* direction is worth **1.2 points of usable
recordings** over pressing in a random one.

But read A2 beside A3, because they disagree in a way that means something.
On time at the correct level the direction matters enormously — `press` 0.6166
against `press_random` 0.5082, over ten points — while on the pass/fail verdict
it is worth one. The octave is one clause of four in `usable`, and fixing it
leaves precision, recall and acquisition where they were. That is the same thing
the ceiling measurement said: solving the octave perfectly still leaves half the
corpus failing on the beat grid.

`press_delayed` is 2.4 points below `press` (p = 0.009), so acting early is
worth something real — which is the one place the listener's timing showed up.

### Predictions

P9 confirmed (0.0% refusals). P10 confirmed — `press_random` got *worse*, 0.5082
against the first run's 0.5328, because it can now reach octaves it used to be
refused. P11 confirmed — C1 fails again, as named in advance. **P1 is decisively
wrong**: 124 of 328 recordings hit the three-press cap, against 60 before. Freed
from the guard, the listener thrashes.

### Verdict

**Adoption not approved.** A1 and A2 fail, C1 fails. A3 passing is the first
primary this line has ever met, and it is not enough on its own.

The honest summary of two runs: the range guard was a real constraint and
removing it bought about a point and a half of usable recordings and five points
of correct-level time — but the button was never going to reach the +21.0
ceiling, because that ceiling is an oracle applied to whole recordings and a
person acts at a moment, three times at most, and only on the one clause of four
that the octave touches.

### Two process failures, both recorded

**The first re-run was void, and not for the reason the precondition was written
to catch.** `tools/eval/build` is a separate CMake tree, so building
`tiktak_core_tests` in `core/build` left `dump_analysis.exe` 1 h 39 min older
than the change under test. That run measured the old mechanism. It was caught
by the registered baseline precondition — written for a different purpose
entirely — and without it the old mechanism's numbers would have been published
as the new one's.

**One recording will not reproduce, and it is not this change.** `RWC_P065`'s
baseline differs between the first press run and every measurement since:
F 0.6266 there against 0.6462 in the void run, 0.6462 in this one, and 369 beats
in seven isolated reruns. Two runs on the old binary and one on the new agree
exactly; the first run is the outlier, and it predates `77e7bae`, so the change
cannot be its cause. The precondition therefore fails against a reference value
that has never reproduced, while its purpose — detect a leak from `77e7bae` — is
met. The mechanism of the original discrepancy is **unknown**, its effect on the
first run's published figures is one recording of 328 with the verdict unchanged
and mean F moved by 0.00006, and it stays on the record unexplained.

## Where the recall is lost, on the corpora that look like the product

`oracle_activation_rwc.json` and `oracle_activation_harmonix.json`, from
`eval.oracle_activation`. No new mechanism and no hypothesis: the existing
oracle harness, pointed at the two full-length corpora it had never been run
on. Recall at 70 ms after a five-second warm-up; the oracle arm feeds the filter
a pulse at every annotated beat and nothing else, through the same
`LiveTracker.observe` seam.

| corpus | n | real | oracle | front end costs | **decoder costs** |
|---|---:|---:|---:|---:|---:|
| Harmonix | 581 | 80.7 | 99.3 | 18.6 | **0.7** |
| RWC-Pop | 100 | 80.2 | 98.0 | 17.8 | **2.0** |
| RWC royalty-free | 15 | 62.4 | 95.8 | 33.4 | 4.2 |
| GTZAN *(published)* | 998 | 66.7 | 92.7 | 26.0 | 7.3 |
| RWC-Genre | 102 | 59.0 | 83.8 | 24.8 | 16.2 |
| RWC-Jazz | 50 | 51.1 | 85.3 | 34.2 | 14.7 |
| RWC-Classical | 61 | 35.5 | 56.0 | 20.5 | **44.0** |
| SMC *(published)* | 217 | 26.1 | 54.6 | 29.0 | 45.4 |

### The cascade A/B is answered before it was run

`tracking/live.hpp` has carried this for a long time: BeatNet's paper reports
0.754 beat F on GTZAN from their two-level cascade against 0.666 from the same
activation through this tracker, and "the A/B that would make it a measurement
is the next piece of work". The measurement above makes it unnecessary for the
material the product is for. **On 681 full-length pop and rock recordings the
decoder loses between 0.7 and 2.0 points.** A better decoder cannot recover
what is not being lost, and porting a cascade would have been building for two
points on pop.

The 45-point decoder loss that made it look urgent is an SMC number, and
RWC-Classical reproduces it at 44.0. That is not a different corpus of songs, it
is a different kind of material: the decoder's loss tracks tempo irregularity
and essentially nothing else — rho −0.66, −0.82 and −0.65 on pop, genre and
jazz, and −0.01 on classical only because its median spread is 0.197 and the
axis has stopped discriminating. Harmonix's median spread is **0.000**.

### What that last number means, and its limit

Harmonix is produced music, most of it cut to a click, so a decoder is being
asked the easiest question there is. That is not a flaw in the measurement — it
is the situation the product's first scenario is in, a user playing a released
track. It does **not** transfer to a band rehearsing, and nothing here measures
that case.

### Two knobs already in the core, unswept on real audio

With a perfect observation, dropping the anchor and loosening the filter both
recover a large share of the decoder's remaining loss on irregular material:

| | shipped | no anchor | roughening 0.08 |
|---|---:|---:|---:|
| RWC-Classical | 56.0 | 64.8 | **68.8** |
| RWC-Jazz | 85.3 | 86.1 | 90.0 |
| RWC-Genre | 83.8 | 87.9 | 87.8 |
| Harmonix | 99.3 | 99.6 | 99.3 |

Both are oracle-fed, so they say the filter is under-agile for irregular tempo
and not that loosening it survives a noisy observation — a more agile cloud also
chases noise, and that has not been measured here. It is worth a sweep on the
real activation before any new decoder is considered, and it is worth nothing
at all for the product's main case, where the numbers are already 99.3.

### What this settles

The remaining recall on full-length songs is **in front of the decoder**, and
`too_few_beats` was already the dominant surviving failure — 84.8% on Harmonix
and 93.5% on RWC. Both now point at the same place: the causal front end. The
one measured candidate for a better observation, Beat This!, is not causal, so
it does not apply to this path, and no causal replacement has been measured.

## What a perfect front end would buy, what causality costs, and what a room does

Three measurements, run together because each was about to be used to justify
building something.

### 1. A perfect observation nearly triples the usable rate — and leaves the octave

`oracle_usable_rwc.json`. The oracle bump from `oracle_activation`, scored
through `live_corpus_benchmark._score_one`. All 328 RWC recordings, no failures.

| corpus | n | usable | recall | what still fails |
|---|---:|---|---|---|
| RWC-Pop | 100 | 0.440 → **0.810** | 0.802 → 0.980 | `wrong_octave` **100%** |
| RWC royalty-free | 15 | 0.333 → 0.867 | 0.624 → 0.958 | `wrong_octave` 100% |
| RWC-Genre | 102 | 0.137 → 0.569 | 0.590 → 0.838 | `wrong_octave` 93% |
| RWC-Jazz | 50 | 0.100 → 0.520 | 0.511 → 0.853 | `wrong_octave` 92% |
| RWC-Classical | 61 | 0.000 → 0.033 | 0.355 → 0.560 | `wrong_octave` 83% |
| **all** | 328 | **0.207 → 0.549** | 0.600 → 0.837 | `wrong_octave` **90%** |

**A caveat that belongs beside the octave column and not below it.** The oracle
activation is a pulse of *equal height* on every beat, so it removes precisely
the amplitude difference that tells a level from its double. Some of that 90% is
the instrument, not the tracker. The recall and precision columns are the
trustworthy ones; the octave residual needs an accented-oracle control before it
is read as a finding.

### 2. Beat This! keeps its advantage without seeing the future

`beat_this_causal_gtzan.json`, 100 GTZAN recordings.

| the model may hear past a beat | F |
|---|---:|
| the whole file | 0.8767 |
| at most 5 s | 0.8689 |
| at most 3 s | 0.8660 |
| at most 2 s | 0.8633 |
| at most 1 s | 0.8459 |

**One second of lookahead costs 3.1 points of F.** That is the result, and it is
sound because all five arms share one postprocessor and differ only in how much
audio the model had heard.

~~The +0.102 advantage over BeatNet-through-this-tracker is the model, not the
bidirectionality; a causal version would still be roughly +0.07 ahead.~~ **That
sentence was wrong and is struck rather than deleted.** These arms decode with
Beat This!'s own `beats_and_downbeats` (`beat_this_causal.py:94`), while the
BeatNet figure it is compared against is an activation driven through
`LiveTracker`. The comparison therefore changes the model *and* the decoder at
once, and neither share is separable from it. Attributing +0.07 to the model is
not supported by this run. Separating it needs Beat This!'s activation through
the same `LiveTracker`, on a corpus `final0` did not train on — this one is
GTZAN, which it did, so the level was never quotable either.

At a one-second step the 1.5 s and 1 s arms read the same prefix, so there are
five distinct points, not six.

### 3. A real room, and a simulation that predicts neither the size nor the shape

Six Harmonix tracks played through a speaker and captured on a phone at 48 kHz
with the room noise deliberately kept. Five aligned; one is void.

| track | annotated bpm | F clean → room | room fails by |
|---|---:|---|---|
| `0837_nottonight` | 87.0 | 0.974 → 0.555 | recall, octave |
| `0116_goodies` | 102.0 | 0.976 → **0.984** | — |
| `0132_iceicebaby` | 115.7 | 0.896 → 0.635 | recall |
| `0707_halfwaygone` | 125.0 | 0.951 → **0.151** | recall |
| `0466_onthedarkside` | 172.0 | 0.810 → 0.337 | recall, octave |

Across the five, mean F 0.922 → 0.532 and usable 0.80 → 0.20.

`0116_goodies` is the control that makes the rest readable: 0.984 in the room,
through the same alignment, decode and scorer. A broken pipeline cannot score
0.98 against untouched annotations, so the others' collapse is the room.

**The simulation understates the damage by a factor of ten.** Its worst cell —
RT60 0.8 s at 10 dB SNR — costs 0.036 of mean F and takes usable from 0.402 to
0.274. The real captures cost **0.390** of mean F. That comparison uses no
tempo column and is the finding. The likely gap is the direct-to-reverberant
ratio: the synthetic tail carries 0.7 of the direct path's energy, and a phone
across a room from a speaker hears far more than that, before any microphone
response or phone-side processing. The five are not a random sample and are
easier than the sweep's subsample (clean F 0.922 against 0.804), which makes
the gap larger rather than smaller.

**It does not predict which recordings are damaged either, and an earlier
version of this section said it did.** That claim came from a tempo column
taken from `live_bpm` in `octave_ceiling_per_track_harmonix.json`, which is the
value the live tracker *held at the end of the file* — on `0707_halfwaygone` it
reads 217 for a song that is 125 BPM and that the same run tracked at 125 for
390 beats. Against the annotated tempo the two columns agree within 2% on only
51% of the subsample, and both orderings dissolve:

| annotated tempo | simulated drop | published as |
|---|---:|---:|
| 0–100 (n=37) | +0.048 | +0.029 |
| 100–140 (n=63) | +0.025 | +0.034 |
| 140–190 (n=15) | +0.057 | +0.046 |
| 190–300 (n=2) | +0.023 | **+0.081** |

The real five are not ordered by tempo either — the slowest loses 0.42, the next
loses nothing, and the largest loss is at 125 BPM. Spearman is −0.60 on n=5,
where nothing short of ±1.00 would mean anything. The same bad column also chose
the six: they were picked for a spread reaching 300 BPM and the set that came
back is 87 to 172, so **fast material was never recorded**, and the two arms
disagree hardest in exactly the band that has two tracks in simulation and none
on tape. **So the mechanism story —
that a reverb tail covers the next beat when beats are short — has no support
here, and neither does "the simulation gets the shape".** What is left is one
number: a real room costs about ten times what the simulation says, and what
distinguishes a `0116_goodies` from a `0707_halfwaygone` is not known.

The void recording is worth reading rather than skipping. `0875_redbelt`'s
windows split into two camps 1.21 beats apart — 2.741 s from the coherent sum,
3.300 s from what the recordist recalls. Scored at both, outside the accepted
set, it gives room F **0.490** and **0.100**. The ambiguity reaches the
conclusion whole, so the recording stays void; the sensitivity check is in the
artifact under `sensitivity`.

`0837_nottonight` was void in the first run and is not any more. It contains two
takes — playback was restarted about 15 s in — and no constant offset can
describe a file holding the same music twice. Discarding the abandoned take
puts the restart at 14.714 s and the alignment then passes its own unchanged
test. The four recordings that already scored carry no session notes and
reproduce to the digit, which is the control on that change.

### 4. What the room does to the activation

Registered in `research/eval/PREREGISTERED_room_diagnosis.md` before any
activation was dumped, with the reading of each candidate fixed there.
`room_activation.py`, on the five aligned captures, against the clean files.

| track | F clean → room | AUC clean → room | salience | floor | width | between beats | level slope | cross peak |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `0116_goodies` | 0.976 → **0.984** | 1.000 → **0.997** | 0.950 → 0.884 | 0.0005 → 0.025 | 0.055 → 0.096 | 0.05 → **0.49** | 0.36 | **0.688** |
| `0132_iceicebaby` | 0.896 → 0.635 | 0.989 → 0.940 | 0.857 → 0.678 | 0.0007 → 0.095 | 0.057 → 0.118 | 0.73 → 0.88 | 0.41 | 0.492 |
| `0837_nottonight` | 0.974 → 0.555 | 1.000 → 0.957 | 0.941 → 0.745 | 0.0003 → 0.090 | 0.050 → 0.100 | 0.02 → 0.97 | 0.78 | 0.447 |
| `0466_onthedarkside` | 0.810 → 0.337 | 0.983 → 0.868 | 0.816 → 0.492 | 0.0030 → 0.174 | 0.085 → 0.167 | 0.28 → 0.87 | 0.36 | 0.321 |
| `0707_halfwaygone` | 0.951 → **0.151** | 0.999 → **0.842** | 0.922 → 0.480 | 0.0007 → **0.205** | 0.060 → 0.188 | 0.05 → **1.09** | 0.70 | 0.307 |

**The damage is in the observation.** The registered discriminability test is
the only candidate that survives its falsifier: AUC falls by 0.115 and 0.157 on
the two worst recordings and by 0.003 on the one that survived. Underneath it,
every part of the beat channel degrades at once — the beats lose half their
height, the floor between them rises **fifty to three hundred fold**, the peaks
roughly double in width, and on the three worst the loudest thing between two
beats is as tall as the beats themselves (0.87, 0.97, 1.09; 1.09 means it is
taller). None of this is a timing error: the cross-correlation lag is 0.000 on
four of the five.

**The phone's gain control is ruled out, and cleanly.** It is real — every
capture compresses, slopes 0.36 to 0.78 — but it runs *backwards* against the
damage: the recording that survived is the most compressed of the five, and the
worst-hit is among the least. Spearman +0.20. This is what the falsifier was
registered for.

Two registered rules did not work, and are recorded rather than adjusted:

* The **decoder** candidate's falsifier is ill-posed. It is defined as "the
  observation survived", and the control recording is the one whose observation
  survived, so it fires there by construction and the rule rejects it. The
  rejection carries no information. It should have been conditioned on the F
  loss.
* The **doubling** threshold was written as a rise of ≥0.15 where a level was
  needed. Every capture rises by more than that, including the survivor, so it
  is rejected — while the level separates the survivor (0.49) from the four
  collapsed (0.87 to 1.09) perfectly. The threshold stands as registered.

**Every observation statistic orders the damage; the one non-observation
statistic does not.**

| statistic | Spearman against F lost |
|---|---:|
| cross-correlation peak against the clean activation | **−1.00** |
| AUC drop / room AUC / room salience / room floor / peak width | ±0.90 |
| between-beat height | +0.70 |
| level slope (gain control) | +0.20 |

How much the room activation still *resembles* the clean one ranks the five
exactly. Eight statistics were examined, so that −1.00 is p = 0.017 alone and
0.13 after correcting for the eight, and none of them was the registered
primary: it is suggestive and it is not established. The consistency across
five statistics that measure different things is worth more here than any one
coefficient.

**What this means for the live path.** The tracker is not making bad decisions
about a good observation in a room; it is being handed an activation in which
the beats and the gaps have nearly the same height. That points the work at the
front end for microphone input — preprocessing, or a model that has heard a
room — and it says the decoder-side ideas that keep being proposed will run on
noise again, exactly as in the earlier salience-versus-decoder finding.

### 5. The room damage does not come back out — and `LiveTracker` is not the place

Registered in `research/eval/PREREGISTERED_room_repair.md`, constants fixed
there and none swept. Six arms on the five aligned captures: three transforming
the audio before BeatNet, three transforming the activation before
`LiveTracker`. Baseline 0.5323, clean ceiling 0.9216, half-gap target 0.7270.

**Replay parity is exact** — 6623 beats against 6623, maximum difference 0.0,
on all five — so the activation arms measured the repair and not the replay.

| arm | mean F | Δ | usable | survivor | |
|---|---:|---:|---:|---:|---|
| baseline (room) | 0.5323 | — | 0.20 | 0.984 | |
| replay, untouched | 0.5323 | +0.0000 | 0.20 | 0.984 | parity |
| `act_subtract_floor` | 0.5204 | −0.0119 | 0.20 | 0.988 | |
| `audio_gate` | 0.4982 | −0.0341 | 0.00 | 0.715 | disqualified |
| `act_normalise` | 0.4828 | −0.0495 | 0.00 | 0.794 | disqualified |
| `act_sharpen` | 0.4465 | −0.0858 | 0.00 | 0.867 | disqualified |
| `audio_both` | 0.4376 | −0.0947 | 0.20 | 0.811 | disqualified |
| `audio_dereverb` | 0.3481 | −0.1842 | 0.00 | 0.405 | disqualified |

**Not one arm helps, and five of six are disqualified for wrecking the
recording that already worked.** By the registered trichotomy this is the last
row: the damage is not removable by cheap post-hoc processing on either side,
and the answer is a model that has heard a room. **So `LiveTracker` does not
need fixing for this** — an observation model that subtracts the risen floor is
the most direct decoder-side answer to the diagnosis, it is `act_subtract_floor`,
and it moves the mean by −0.012.

That also settles the argument the split was built to settle. The claim that all
room damage reaches the tracker through the activation is true and does not
imply the front end is where the repair goes; here neither side takes it out,
which no amount of reasoning about what `LiveTracker` can see would have told
us.

**What the per-track numbers add, and what they do not.**

| track | baseline | best arm | worst arm |
|---|---:|---:|---:|
| `0116_goodies` | 0.984 | 0.988 `subtract_floor` | 0.405 `dereverb` |
| `0132_iceicebaby` | 0.635 | **0.781** `audio_gate` | 0.443 `dereverb` |
| `0837_nottonight` | 0.555 | 0.562 `subtract_floor` | 0.329 `sharpen` |
| `0466_onthedarkside` | 0.337 | 0.343 `normalise` | 0.162 `subtract_floor` |
| `0707_halfwaygone` | 0.151 | **0.427** `act_sharpen` | 0.151 baseline |

The transforms move individual recordings a great deal — the worst capture
nearly triples under `act_sharpen`, and `audio_gate` is worth +0.146 on
`iceicebaby` — but each helps a *different* recording and each pays for it
somewhere else. `act_sharpen` takes `0707` from 0.151 to 0.427 while taking
`0837` from 0.555 to 0.329.

That is the signature of a transform whose right strength depends on the
recording, and it is a **hypothesis for new data, not a result**. Choosing per
recording, or sweeping strength, on these same five would be fitting the set the
answer is read on; the registration says so and it is worth repeating here,
because the temptation is exactly proportional to how good 0.151 → 0.427 looks.

**Where this points.** A model that has heard a room. The five captures are the
only real room data in the repository, and
[section 3](#3-a-real-room-and-a-simulation-that-predicts-neither-the-size-nor-the-shape)
found the synthetic room understates the damage tenfold and does not predict
which recordings suffer — so augmenting training with `room_degradation.py`'s
impulse responses would be training on the wrong distribution. Real captures are
needed, and they are needed as *training* data now and not only as a
measurement.

The artifact records `clean: false`: the script under test was untracked when it
ran, which is the change itself, and the commit that follows it is that script.

### 6. The room, measured — and a simulation that still fails, differently

A second session recorded a swept sine, sixty seconds of silence and two of the
same tracks, with nothing moved between them. Registered in
`PREREGISTERED_room_simulation.md` before the simulation was built.

**The chain is not linear time-invariant.** Three identical sweeps 13 s apart,
at levels within 0.6 dB, give responses correlating 0.90 to 0.96. Three
alternative explanations were tested and refuted:

| explanation | test | result |
|---|---|---|
| noise in the tail | correlate over growing windows | already 0.944 at 20 ms, 8 dB below peak; flat thereafter |
| sub-sample misalignment | align to 0.02 of a sample | adds at most 0.012 |
| no signal in the varying bands | measurement SNR per band | 104 dB at 30–60 Hz |

**The variation is all in the bottom two octaves** — 14.2 dB of spread at
30–60 Hz, 9.8 dB at 60–125 Hz, against ≤2 dB above 125 Hz and ≤0.2 dB above
2 kHz. The top of the chain is highly repeatable; whatever the phone does below
125 Hz, it does differently each time.

**Two measurements settle an older question on their own.** RT60 is 0.33–0.37 s,
*shorter* than the 0.4 and 0.8 the invented room used, and the captures' SNR is
17 dB where it used 10. **The invented room was harsher than the real one on
both knobs and cost 0.036 where the real one costs 0.390.** The tail was never
too short and the noise was never too quiet — the character of the response was
wrong, not its size.

**The measured simulation fails its registered acceptance:**

| track | clean | real room | simulated | |
|---|---:|---:|---:|---|
| `0116_goodies` | 0.976 | 0.938 | **0.809** | error −0.129, tolerance ±0.05 |
| `0707_halfwaygone` | 0.951 | 0.204–0.340 (void) | **0.581** | outside the interval |

Criterion 1 (level) fails. Criterion 2 (ordering) **passes** — and that is new,
because the invented room damaged everything equally.

The failure has one shape: **the simulation damages uniformly where the room
does not.** Real drops are 0.038 and ≈0.68; simulated drops are 0.167 and 0.37.
It over-damages the track that survives by four times and under-damages the one
that collapses by half. A convolution applies one filter to all material, so it
must damage all material similarly — and the room's defining property, the one
nothing has yet predicted, is that it destroys some recordings and leaves others
alone.

**Not approved for augmentation.** The fallback is real captures.

One caveat on the registered bar, which is worth stating because it is not a
reason to move it. "Reproduce the room" is the right criterion for a simulator
used to *predict* a rate. For a simulator used to *augment training* the
criterion is different — training does not need the exact room, it needs a
distribution containing it — and that criterion is end-to-end: train with it,
evaluate on real captures. That test is not this one and was not run.

### 7. The front end is worth more in a room than anywhere else

Registered in `PREREGISTERED_beat_this_front_end.md`. Beat This!'s activation
driven through the **same** `LiveTracker` BeatNet is driven through, so the
decoder is constant and only the observation differs.

**The delivery control first.** The Beat This! arm reaches the tracker through
`--live-activation` on an analytic availability delay, while the shipped path
uses BeatNet's recorded release schedule. BeatNet's own activation through the
same replay seam scores 0.5413 against 0.5323 — **the delivery path is worth
+0.009**, so the comparison below is between models and not between seams.

| track | BeatNet room | Beat This! room | clean, Beat This! |
|---|---:|---:|---:|
| `0116_goodies` | 0.984 | 0.960 | 0.998 |
| `0132_iceicebaby` | 0.635 | **0.778** | 0.986 |
| `0466_onthedarkside` | 0.337 | **0.571** | 0.940 |
| `0707_halfwaygone` | 0.151 | **0.548** | 0.981 |
| `0837_nottonight` | 0.555 | **0.911** | 0.991 |
| **mean** | 0.5413 | **0.7536** | 0.9792 |

**+0.212 of F in a room, with the decoder held constant.** That is the largest
single improvement measured anywhere in this repository, and it is on real
captures rather than on a corpus. The worst recording goes from 0.151 to 0.548.

**And the room still costs the better model 0.226.** Beat This! falls from 0.979
to 0.754. The registered reading of question 1 holds as written: on the two
tracks where BeatNet's AUC fell by ≥0.10, Beat This!'s fell by 0.137 and 0.097,
both more than half — **the room damages any front end, and no model choice
avoids needing room data.** Both statements are true at once and neither
replaces the other.

The activation tells the same story more directly. On `0707_halfwaygone` the
room floor is 0.0133 under Beat This! against **0.2049** under BeatNet — fifteen
times lower — and salience 0.751 against 0.480. The gaps still fill, but far
less.

**On clean files, decoder held constant, 100 GTZAN recordings by stride:**

| front end | mean F | usable |
|---|---:|---:|
| BeatNet | 0.6813 | 0.48 |
| Beat This! | **0.8196** | **0.68** |

**+0.138 of F and +20 points of usable.** Registered threshold was 0.03. The
registration's contamination premise was later corrected: official `final*`
checkpoints exclude GTZAN, and BeatNet `model_1` also withholds it. This is
therefore a held-out, matched-decoder system gap, not a train-on-test upper
bound. It still differs in training corpora, recipe and capacity, was produced
from a dirty tree, and used 100 recordings selected by stride, so P0 requires a
clean full-split repeat before quoting it as the benchmark level. What it does
already establish is that the +0.102 struck from
[section 2](#2-what-a-perfect-front-end-would-buy-what-causality-costs-and-what-a-room-does)
was not inflated by the decoder swap — held constant, the gap is larger, not
smaller.

Two faults in the registration, recorded rather than adjusted:

* **AUC drop was the wrong statistic to hang question 1 on.** It is a difference
  between two numbers both near 1.000, and it says "damaged similarly" while the
  absolute floor differs fifteenfold and the beats recovered differ by 0.212.
  The registered reading is reported above as registered; it is answering a
  narrower question than the one that mattered.
* **`between_beat_ratio` divides by the flanking beats** and returns 14.79 on
  one Beat This! room arm, where a few intervals have near-zero flanks. As a
  level it is unreadable in that regime; only its clean-versus-room direction is.

### What these three change together

The oracle budget said the decoder costs 0.7 to 2.0 points on full-length songs
and the work is all in the front end. **That is true of clean files and false in
a room.** Four of five real captures lost between 0.26 and 0.80 of F — more than
the front end, the decoder and the octave combined. Any claim about where the
live path loses its beats now has to say whether it is talking about a decoded
file or a microphone, because on this evidence they are different problems.

The corollary is about method, not about rooms: **the tempo of a recording comes
from its annotations.** A tracker's own reading is an outcome, and using it as a
covariate lets the thing being measured choose the axis it is measured on. The
first version of this section did that and produced a monotone table in both
arms that is not there.

## M0a-M0e, S0, S1 and C1: where the preregistered causal results live

The runs are reviewed in their own files rather than summarised here, because
each carries a provenance block that a summary would strip.

| run | verdict | review | raw |
|---|---|---|---|
| S0 — reset horizon | positive | [`S0_RESET_REVIEW_20260811.md`](S0_RESET_REVIEW_20260811.md) | `s0_reset_gtzan_harmonix_20260811.raw.json` |
| M0a — oracle ladder | `band3_decoder_not_falsified` | [`M0A_REVIEW_20260811.md`](M0A_REVIEW_20260811.md) | **outside the repository** — path and SHA-256 in the review |
| M0b — time-varying meter oracle ladder | `inconclusive` | [`M0B_REVIEW_20260812.md`](M0B_REVIEW_20260812.md) | **outside the repository** — path and SHA-256 in the review |
| M0c — meter-transition trace | `mixed` | [`M0C_REVIEW_20260812.md`](M0C_REVIEW_20260812.md) | **outside the repository** — path and SHA-256 in the review |
| M0d — decoder path-state reacquisition | `phase_hysteresis_bottleneck` | [`M0D_REVIEW_20260812.md`](M0D_REVIEW_20260812.md) | **outside the repository** — path and SHA-256 in the review |
| M0e — paired non-oracle decoder regression | `non_oracle_candidate_regression` | [`M0E_REVIEW_20260812.md`](M0E_REVIEW_20260812.md) | **outside the repository** — path and SHA-256 in the review |
| S1 — stateful block-training ablation | `stateful_training_negative` | [`S1_REVIEW_20260814.md`](S1_REVIEW_20260814.md) | **outside the repository** — path and SHA-256 in the review |
| C1 — training-data scaling curve | `inconclusive` | [`C1_REVIEW_20260816.md`](C1_REVIEW_20260816.md); [`independent review`](C1_INDEPENDENT_REVIEW_20260820.md) | [`C1_RECORDS_20260816.json`](C1_RECORDS_20260816.json) — per-work records, in the tree |

**C1 is the first of these whose records are in the repository.** The others
give an out-of-repository path and a digest, which lets a reviewer audit a claim
but not recompute one — C1's first external reviewer could not repeat the
arithmetic for exactly that reason. The bundle carries every per-work metric
verbatim plus the SHA-256 of each file it was copied from, and no interval,
class or verdict.

The implementer's C1 review records two prior review passes, including the
correction of the `selection_sensitive` justification and addition of the
missing registered endpoint. Because the resulting review was still authored
by the party that implemented C1, those passes were not used as independent
acceptance evidence here.

**C1 was independently accepted on 2026-08-20.** That audit authenticated all
nine raw run files and all eighteen selected/common evaluations, reimplemented the
registered bootstrap without importing the project summariser, and compared 155
numeric outputs only afterwards. It confirmed the verdict with no discrepancy
above `1e-12` and recorded four non-invalidating wording/metadata findings in
[`C1_INDEPENDENT_REVIEW_20260820.md`](C1_INDEPENDENT_REVIEW_20260820.md).

**The next curve is registered as a stop.** Power was simulated from C1's own
seed-by-work matrix, through the registered resample rather than a normal
approximation, and validated against C1's measured width (0.0626 against
0.0628). It says the binding constraint is the development population, not the
seed count: forty seeds on the present 77 works -- sixty runs, of order three
hundred GPU-hours -- still returns `inconclusive`, and every contrast available
in C1 is undecided at +0.03, including the wider `F1_100 - F1_25` span. See
[`PREREGISTERED_C2.md`](../eval/PREREGISTERED_C2.md), which registers entry
conditions rather than a run, so that a later underpowered repeat cannot be
reported as a result.

### What auditing the older runs turned up

Checking whether the older runs could be given the same treatment meant first
asking whether the artifacts their reviews cite still exist and still hash to
what the reviews claim. Across the eight reviews there are 31 distinct hex
citations, 12 of them truncated in the prose (`e04881ec4344e451…`).

Three cited artifacts are **not present in what could be read on this machine**:

| digest | cited by | what it is |
|---|---|---|
| `e04881ec…` | M0a, M0b, M0c, S0 | the product binary those runs used |
| `81eceb2e…` | M0a, S0 | the input manifest those runs used |
| `05b9a97e…` | M0b | the M0b selection artifact |

Everything else resolves: all eight cited run commits exist as git objects, so
the *code* behind every run is recoverable, and every cited **output** still
hashes to its recorded value — `m0a-full-8w-3b91cee`, `m0b-full-8w-1b0cb7c`,
`m0c-full-8w-c4c5b0c`, `m0d-full-8w-b537626`, `m0e-full-8w-6811a16`,
`s0-full-8w-5d645b2`. The evidence those reviews rest on is verifiable. What is
gone is the ability to *regenerate* four of them: the binary exists in no
worktree here, and the four surviving `dump_analysis.exe` builds all hash
differently.

| can be regenerated | records checkable against |
|---|---|
| M0d, M0e, S1, C1 | a surviving toolchain |
| M0a, M0b, M0c, S0 | their surviving outputs only |

**The retrofit is complete, 2026-08-16.** All eight runs now carry a committed
records bundle — 26.6 MB in total — and every one reproduced its review's
published table from that bundle alone. Seven reproduced exactly. The eighth,
M0e, reproduced every per-arm value exactly and its paired *intervals* only to
the third decimal, because that document does not specify the paired draw
precisely enough to repeat; details in its own review. Nothing in the retrofit
changed a verdict, which is the useful result: the August reviews were doing
their arithmetic correctly, and what was missing was never the numbers but the
ability of anyone else to check them.

Two honest limits on this audit. It skipped 70 paths it could not read
(access-denied directories under the visualizations tree), so "not present"
means "not found in what could be read". And a first version of it was wrong in
both directions: it matched only full-length digests, so it saw 19 of the 31
citations and missed the truncated ones — which is how M0a and S0 were initially
misfiled as regenerable — and it counted git commit SHAs and a fragment of the
artifact directory's UUID as missing artifacts. Any successor should classify a
hex token before declaring it lost.

**S1's verdict name is narrower than the run.** It compared two *trained* arms
and found no difference in bar phase: −0.0045 [−0.0194, +0.0102] against a +0.03
gate. The registered A0 diagnostics, added on review because none of the four
verdict names can express this, show both trained arms beating the frozen
published model by about +0.10 of bar-phase F1.

**That +0.10 is one genre.** 72.4% of it comes from the seven Candombe works,
where the frozen model scores 0.023 — chance — and the trained arms reach 0.970.
Excluding Candombe the gain is +0.033 [+0.001, +0.068]; on RWC2, 63 of the 84
works and the material closest to the product, +0.038 [−0.001, +0.077], which
straddles zero. A3 adapts strongly to a genre the published model could not
track at all and moves everything else a little or not measurably. What that
does establish is *where* the missing capacity was: the frozen convolution and
LSTM layer 0 already carry candombe's structure, and only the readout was wrong.

The one effect clearing zero is operational: **−7.0 [−11.2, −3.4] false switches
per five minutes** for the stateful arm. The absolute levels invite a stronger
story — 47.3 untrained, 52.9 reset, 45.9 stateful — but against A0 neither arm
separates (+5.57 [−4.45, +14.26] and −1.43 [−13.03, +7.68]), so "reset regresses
churn and carried state fixes it" is not established. Only "stateful churns less
than reset" is, and because the registered condition is a one-sided ceiling on
an increase, it passes the gate without entering the verdict. It needs its own
preregistered confirmation rather than the authority of this run.

Three safety gates are recorded as failed and **all three intervals contain
zero**: they fail as "not demonstrably inside the tolerance", not as "the
candidate is worse". That is what these tolerances produced against the variance
observed at 84 works rather than an inevitability — but they were sized for a
candidate with a real effect whose cost needed bounding, and a registration that
thinks a null is plausible should size the tolerance to the interval it can
afford, or say in advance that a straddling interval is inconclusive rather than
failed.

**The M0a-M0e and S1 raw artifacts are not in the tree.** They were written to the
tool's own output directory. Each review file is the durable pointer: absolute
path, SHA-256, run commit, and a recomputation done from per-record data without
reading the artifact's own summary. Any future run whose output lands outside
`research/results/` needs the same treatment before its verdict is used
anywhere.

Two things the reviews carry that the verdicts do not:

* **M0a's format-sensitivity guard is inert.** Both registered perturbations sit
  inside the ±70 ms window `BarTracker` maximises over, and both come back at
  exactly 0.0. M0b does not inherit that guard: its profiled-oracle replacement
  is equivalent to A1 within 0.0011, while the positive control shifted by one
  tactus collapses to 0.0019. Both registered M0b sensitivity conditions pass.
* **The two corpora disagree about which input is the limit.** On GTZAN the
  downbeat-channel gap is the wider one; on Harmonix it is the grid gap, and the
  best rotation of the predicted grid buys 0.006 over what `BarTracker` already
  chooses. On full-length material the phase decision is not where the loss is.
  These are diagnostic gaps and not component costs — on both corpora the two
  single-substitution gaps sum to more than the joint one, so the decoder is not
  apportioning damage additively and no per-component share can be read off it.

M0b adds a different boundary: static reference phase and grouping are strong,
but only 0.0837 of annotated meter changes are acquired within two bars. Its
verdict is therefore `inconclusive`, and the M0b-gated S2/metrical-adapter path
remains closed pending a focused transition diagnostic.

M0c supplies that trace but not a neural permission. Only 61/123 transitions
fully observe the two-bar endpoint. Among 59 observable failures, 48 acquire
late, at a median five new-meter bars. `acquired_late` was omitted from M0c's
registered dominance gate, so the formal result is `mixed`; descriptively the
delay class is 0.833 [0.700, 0.950] at work level.

M0d closes that next gate under fixed oracle/reference evidence. Merely reading
the latest path at the existing switch cost has no effect, and cost 8 remains
null. At cost 2, acquisition within two bars improves by +0.581 [0.425, 0.731]
while stable exact-position accuracy improves by +0.020 [0.011, 0.033]. Free
switching is unsafe: the zero-cost control causes 3,829 path/held-output changes
and loses 0.072 [-0.133, -0.018] stable accuracy. The formal result is
`phase_hysteresis_bottleneck`; the next gate is a paired non-oracle decoder
regression for the frozen cost-2 candidate, not S2 or a product-default change.

## P1-B0 replay session: GTZAN through a room, 2026-09-29

Preregistered in `research/eval/PREREGISTERED_P1B0.md` (revision 2026-09-25),
scored by `research/eval/replay_programme.py score`, and kept per take in
`P1B0_RECORDS_20260929.json` (scored at commit `e92e843`). Twenty GTZAN
excerpts, two per genre and chosen by position, were played through the speaker
from room sessions 1–3 and captured on an iPhone at 1 m and 3 m. The
programmes were at two levels 12 dB apart, set in the file. The tracker is
frozen BeatNet `model_1`. GTZAN is held out from it, so no training-set bias
applies.

The clean arm is each programme's own digital loopback, not the source excerpt.
The tracker is not smooth enough for anything else (see *controls* below).

| cell | aligned | F clean | F room | room − clean [95% CI] | usable room |
|---|---:|---:|---:|---|---:|
| near, normal | 19/20 | 0.789 | 0.473 | −0.316 [−0.433, −0.203] | 0.16 |
| near, quiet | 20/20 | 0.704 | 0.342 | −0.362 [−0.495, −0.235] | 0.10 |
| far, normal | 20/20 | 0.765 | 0.345 | −0.420 [−0.543, −0.303] | 0.05 |
| far, quiet | 20/20 | 0.704 | 0.247 | −0.457 [−0.603, −0.306] | 0.10 |

Clean `usable` is 0.60 at the normal level and 0.50 at the quiet one.

**The room loss replicates on a held-out corpus.** Five Harmonix captures lost
0.390 of mean F. Here every cell loses 0.32 to 0.46 on GTZAN, and every interval
lies far outside the digital-path control. The room takes the usable rate from
about half of excerpts to between one in twenty and one in six.

**Distance and level are real but smaller, and not yet resolved.** Paired on the
same excerpts, 3 m costs 0.114 [−0.256, +0.020] more room F than 1 m at the
normal level and 0.095 [−0.220, +0.015] at the quiet one. Both intervals touch
zero. The −12 dB level costs about 0.1 of room F at either distance. Part of
that is the tracker's own level sensitivity, which the table removes by pairing
each level with its own loopback: within-level losses grow from 0.316 to 0.362
near and from 0.420 to 0.457 far.

**Controls, with no room in either.** `digital_path`: float excerpt against its
24-bit loopback, −0.005 [−0.035, +0.017], with 7 of 20 excerpts changed.
`tracker_level`: quiet loopback against normal, −0.061 [−0.132, +0.001], with
17 of 20 changed. The live tracker is deterministic but not smooth. `rock.00025`
scores 0.622, 0.434 and 0.203 as float, 24-bit and 16-bit versions of the same
music.

**Gates.**

- **A1 met:** 79 of 80 takes aligned at first attempt on two agreeing slates.
  The one loss is `blues.00025` on near/normal: the phone started recording
  about 1.4 s after playback, so that take's head slate was never captured. The
  in-session `check` read that pass as 0/20, because it anchored on the first
  slate only. It now takes a stated programme offset that places the windows and
  nothing else.
- **A2: finite, and narrowed.** The per-excerpt SD of the paired difference
  is 0.27–0.35. For a ±0.03 half-width, the worst cell (far, quiet) needs 511
  [296, 1089] excerpts. The contract was narrowed to ±0.05 in a dated revision
  written after the session. At ±0.05 the worst cell needs **184 [107, 392]**
  for BeatNet and **152 [88, 323]** for Beat This!. A ±0.05 interval resolves the
  room loss but not the ~0.1 contrasts between cells.
- **A3 not decidable:** person-minutes were not logged.
- **A4 met:** GTZAN is withheld from `model_1`.

**Deviations from the registration, recorded rather than absorbed.**

- The USB microphone was not recorded, so every cell is the phone and the
  device factor is unmeasured.
- Speaker model, playback chain and room dimensions were not recorded beyond
  "the same as sessions 1–3".
- The near/normal pass was not re-recorded after its in-session failure.
- The phone's OS processing is recorded as the iPhone's standard processing,
  left unchanged, with its contents unknown.

By genre, averaged over cells (clean → room): disco 1.00 → 0.43, metal
0.98 → 0.36 and country 0.73 → 0.20 lose the most. Blues 0.69 → 0.53 and rock
0.65 → 0.43 lose the least. Twenty excerpts is two per genre, so this is
description, not a finding.

### Beat This! on the same takes: the room loss is mostly the front end's

Scored with `--beat-this models/beat_this.onnx` (`final0`, also held out from
GTZAN) and kept in `P1B0_BEAT_THIS_RECORDS_20260929.json` (commit `277a70c`).
Its activation goes into the same `LiveTracker` and is paired with the same
loopback clean arm. Beat This! is bidirectional over the whole excerpt, so this
is a bound on what a better observation could give in this room, not a causal
model's number.

| cell | BeatNet clean → room | Beat This! clean → room | Beat This! room − clean [95% CI] | usable room, BeatNet / Beat This! |
|---|---|---|---|---:|
| near, normal | 0.789 → 0.473 | 0.846 → 0.794 | −0.052 [−0.121, +0.017] | 0.16 / 0.68 |
| far, normal | 0.765 → 0.345 | 0.832 → 0.766 | −0.066 [−0.167, +0.036] | 0.05 / 0.55 |
| near, quiet | 0.704 → 0.342 | 0.835 → 0.612 | −0.224 [−0.334, −0.121] | 0.10 / 0.30 |
| far, quiet | 0.704 → 0.247 | 0.835 → 0.649 | −0.187 [−0.327, −0.057] | 0.10 / 0.60 |

Beat This! clean `usable` is 0.65 at both levels.

**At a normal level the room costs Beat This! almost nothing.** The loss is
−0.05 to −0.07 and both intervals include zero. Its usable rate in the room,
0.55–0.68, matches its clean rate of 0.65. The same takes cost BeatNet 0.32–0.42.
Paired on the same room takes, Beat This! leads BeatNet by +0.27 to +0.42 of F,
and every interval excludes zero. On clean audio it leads by only +0.06 to +0.13.
This repeats, larger and on a held-out corpus, the Harmonix finding that the
front end is worth most in a room (+0.212 room against +0.138 clean).

**What does cost Beat This! is level, not distance.** Going from 1 m to 3 m moves
its room F by −0.014 [−0.100, +0.073] at the normal level and +0.037
[−0.111, +0.172] at the quiet one. Dropping 12 dB moves it by −0.150
[−0.243, −0.071] at 1 m and −0.118 [−0.232, −0.022] at 3 m. Its own digital
level control is +0.003 [−0.014, +0.020], so this is acoustic: the music sinking
toward the room's noise floor and the phone's processing, not a model that
dislikes quiet input. BeatNet's `tracker_level` control is −0.061, and its room
loss is large at both levels. Its failure in a room does not depend on level
the way Beat This!'s does.

**Controls.** For Beat This!, `digital_path` is −0.008 [−0.046, +0.022] (7/20
changed) and `tracker_level` is +0.003 [−0.014, +0.020] (9/20 changed).
