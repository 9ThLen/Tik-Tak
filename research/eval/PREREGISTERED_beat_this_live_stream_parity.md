# Beat This! Live stateful step parity — registered 2026-12-07

## Question

Do `models/beat_this_live_stream.py` (a stateful step that takes k new
spectrogram frames and carries convolution history and attention keys between
calls) and its ONNX export compute, frame by frame, the same beat and downbeat
logits as the official whole-file pass of the pinned Beat This! Live
checkpoints?

This is an identity check. Passing licenses the step as an implementation of
those checkpoints and, because the model is causal, licenses whole-file
activations as exactly what a correct stream produces — leaving only arrival
time to be modelled. It does not validate the audio frontend, peak picking,
the tracker, product quality, or cost on a phone.

## Why the upstream streamer is not the candidate

The upstream repository's `emulated_streaming_predict` was measured on
2026-12-07 (CPU, one thread, `pop.00025`, window 512, KV cache on): 281 ms per
20 ms frame, and its logits do not reproduce the whole-file pass (beat
correlation 0.32 for Live, −0.04 for Zero). It rotates the frequency attention
by the frame index and recomputes the whole buffer every frame. The step under
test is a separate implementation.

## What was seen before this registration

Development diagnostics from a dirty tree, which cannot be accepted:
`pop.00025` (GTZAN, 1501 frames, upstream `LogMelSpect`), PyTorch step against
the reference, maximum absolute logit difference 8.6e-6 (Live, chunks 1 and 4)
and 4.1e-5 (Zero, chunks 1 and 4). No ONNX graph had been exported. The
tolerance below is the project's existing export guard in
`models/export_beat_this.py`; it was not chosen from these numbers.

## Inputs fixed before the run

- Checkpoints: `beat_this_live` and `beat_this_live_zero` in
  `models/manifest.json`; each file must match its pinned SHA-256.
- Reference: the upstream code at `CPJKU/beat_this_live@353065f` (path given on
  the command line), `BeatThis` built from the checkpoint's own
  hyperparameters, strict state loading, eval mode, one forward pass over the
  whole spectrogram. The report records the git blob hash of every reference
  source file used; `beat_this/model/roformer.py` must be `4d13049`… and
  `beat_this/model/beat_tracker.py` `7c214fb`…, the blobs at that revision.
- The one substitution in the reference: upstream evaluates its sliding-window
  attention with `flex_attention`, which does not compile on this CPU build.
  The reference replaces only that call with scaled-dot-product attention under
  an explicit boolean mask of the same predicate (`key <= query` and
  `key >= query − W`). The report records whether that mask equals upstream's
  own `mask_mod` evaluated on the full index grid; if it does not, or cannot be
  evaluated, the run is inconclusive.
- Input: 30 seconds at 22,050 Hz generated deterministically by
  `models/export_beat_this_live.py` — the recipe of the existing Beat This!
  runtime parity (110 Hz and 440 Hz tones, white noise with seed `20260809`,
  impulses every 0.5 s), lengthened from 8 s so that the stream runs past the
  512-frame attention window and every cache evicts. Transformed by the
  project's log-mel frontend `research.eval.beat_this_onnx.log_mel_spectrogram`.
  The report records hashes of the audio and the spectrogram.
- Candidates, each started from the zero state at position 0: the PyTorch step
  at chunk 1 and chunk 4, and the ONNX graph exported by the same script
  (dynamo exporter, weights inlined) run in onnxruntime on the CPU at chunk 1
  and chunk 4.

## Registered decision rule

For every checkpoint and every candidate, compute the maximum absolute
difference over both heads and all frames. The step passes only if all eight
are at most `1e-4`. A shape disagreement is a failure.

The run is accepted only when shared provenance reports `tree_clean: true`, and
the JSON report must be written outside the repository, as for the existing
runtime parity.

## Recorded, not gated

onnxruntime milliseconds per call (median and 95th percentile) with one
intra-op thread at chunk 1 and chunk 4, the same for PyTorch eager, and the
ONNX file's size and SHA-256. These are numbers from the development laptop
(i5-9300H), not from a phone; the device measurement remains a separate gate.

## Interpretation

- Pass: the step and its ONNX graph are the published model. Stream results may
  be attributed to Beat This! Live, and the whole-file activations used by the
  2026-12-06 bench are what a correct stream computes.
- Fail: no streaming result may be attributed to Beat This! Live until the step
  is corrected and this comparison repeated under a new registration.
- Infrastructure, provenance or reference-mask failure: inconclusive.

No tolerance widening, alternate input, output remapping or frame exclusion is
permitted after seeing the result.
