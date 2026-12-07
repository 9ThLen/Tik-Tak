"""Export Beat This! Live as a stateful streaming step to ONNX, and hold it to the model.

    python models/export_beat_this_live.py models/beat_this_live.ckpt models/beat_this_live_step.onnx

    python models/export_beat_this_live.py models/beat_this_live.ckpt models/beat_this_live_step.onnx \\
        --verify-only --upstream <beat_this_live source tree> --report <outside-repository>/parity.json

The graph is one call of `BeatThisLiveStep` (models/beat_this_live_stream.py):

    inputs   spect (1, k, 128) float32, position (1,) int64, then the state tensors
    outputs  beat (1, k), downbeat (1, k), then the next state, same order and shapes

k is dynamic (1..W). The caller feeds the outputs' state back as the next
call's inputs and advances `position` by k; zeros at position 0 is the start.
Logits at frame t predict the beat at frame t + label_shift.

--verify-only runs research/eval/PREREGISTERED_beat_this_live_stream_parity.md:
the PyTorch step and the ONNX graph, at chunk 1 and chunk 4, against the
upstream whole-file pass of the pinned checkpoint, plus timing that is recorded
but not gated.

Needs torch, onnx, onnxscript and onnxruntime; --verify-only also needs the
upstream source tree (github.com/CPJKU/beat_this_live at the manifest's pinned
revision) and its dependencies einops and rotary-embedding-torch. It is put on
sys.path ahead of the offline beat-this package, which shares its import name.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import pathlib
import subprocess
import sys
import time

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch.nn import functional as F

HERE = pathlib.Path(__file__).resolve().parent
REPOSITORY = HERE.parent
for path in (HERE, REPOSITORY):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from beat_this_live_stream import BeatThisLiveStep, stream  # noqa: E402
from research.eval.beat_this_onnx import SAMPLE_RATE, log_mel_spectrogram  # noqa: E402
from research.eval.provenance import digest, provenance  # noqa: E402

MAX_ACCEPTABLE_DIFF = 1e-4          # the existing export guard; see the registration
PARITY_SCHEMA = "tiktak.beat_this_live_stream_parity/v1"
PARITY_AUDIO_SECONDS = 30
PARITY_AUDIO_SEED = 20260809
CHUNKS = (1, 4)
OPSET = 18
UPSTREAM_REVISION = "353065f154b50442b1bddfa5c020a40f0e64c564"
# git blob hashes of the reference model code at UPSTREAM_REVISION
UPSTREAM_BLOBS = {
    "beat_this/model/roformer.py": "4d1304913f1e8a6fbc255af1427170bd1fc3c40f",
    "beat_this/model/beat_tracker.py": "7c214fb547d61e0cfca66c594e361ec148dc8a86",
}
LIVE_ARTIFACTS = ("beat_this_live", "beat_this_live_zero")


def io_names(step: BeatThisLiveStep) -> tuple[list[str], list[str]]:
    states = [name for name, _ in step.shape.state_shapes()]
    return (["spect", "position", *[f"in_{n}" for n in states]],
            ["beat", "downbeat", *[f"out_{n}" for n in states]])


def export(checkpoint: pathlib.Path, target: pathlib.Path) -> None:
    step = BeatThisLiveStep.from_checkpoint(checkpoint)
    inputs, outputs = io_names(step)
    k = 4
    args = (torch.zeros(1, k, step.shape.spect_dim), torch.tensor([0]), *step.initial_state())
    frames = torch.export.Dim("frames", min=1, max=step.shape.window)
    # torch.export groups forward's *state into one entry, so the spec nests it.
    dynamic = ({1: frames}, None, tuple(None for _ in args[2:]))

    staged = target.with_name(f".{target.name}.tmp")
    try:
        # Captured here rather than inside torch.onnx.export, whose compatibility
        # layer turns the nested tuple into a list and then rejects its own spec.
        captured = torch.export.export(step, args, dynamic_shapes=dynamic, strict=False)
        program = torch.onnx.export(captured, dynamo=True, input_names=inputs,
                                    output_names=outputs, opset_version=OPSET)
        program.save(str(staged))
        # One self-contained file: the exporter may have written a weights sidecar.
        onnx.save_model(onnx.load(str(staged)), str(target), save_as_external_data=False)
    finally:
        for leftover in staged.parent.glob(f"{staged.name}*"):
            leftover.unlink()
    worst = _onnx_against_step(step, target)
    if worst > MAX_ACCEPTABLE_DIFF:
        raise SystemExit(f"export disagrees with the PyTorch step by {worst:.2e}; do not use it")
    print(f"verified against the PyTorch step: max abs diff {worst:.2e}")


def _session(path: pathlib.Path) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def onnx_stream(session: ort.InferenceSession, step: BeatThisLiveStep, spect: np.ndarray,
                chunk: int) -> tuple[np.ndarray, np.ndarray, list[float]]:
    inputs, _ = io_names(step)
    state = [s.numpy() for s in step.initial_state()]
    beats, downbeats, calls = [], [], []
    for start in range(0, spect.shape[0], chunk):
        feed = {"spect": spect[None, start:start + chunk], "position": np.array([start], np.int64)}
        feed.update(zip(inputs[2:], state))
        began = time.perf_counter()
        beat, downbeat, *state = session.run(None, feed)
        calls.append(1000 * (time.perf_counter() - began))
        beats.append(beat[0])
        downbeats.append(downbeat[0])
    return np.concatenate(beats), np.concatenate(downbeats), calls


def _onnx_against_step(step: BeatThisLiveStep, target: pathlib.Path) -> float:
    spect = np.random.default_rng(0).normal(size=(64, step.shape.spect_dim)).astype(np.float32)
    beat, downbeat = stream(step, torch.from_numpy(spect), 4)
    ob, od, _ = onnx_stream(_session(target), step, spect, 4)
    return float(max(np.abs(beat.numpy() - ob).max(), np.abs(downbeat.numpy() - od).max()))


# ------------------------------------------------------------ the reference ----

def _git_blob(path: pathlib.Path) -> str:
    data = path.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def reference_model(upstream: pathlib.Path, checkpoint: pathlib.Path):
    """The upstream BeatThis, its flex attention replaced by the same mask in SDPA."""
    blobs = {name: _git_blob(upstream / name) for name in UPSTREAM_BLOBS}
    if blobs != UPSTREAM_BLOBS:
        raise SystemExit(f"upstream tree is not the registered revision: {blobs}")
    sys.path.insert(0, str(upstream))
    from beat_this.model import roformer
    from beat_this.model.beat_tracker import BeatThis
    if pathlib.Path(roformer.__file__).resolve().parents[2] != upstream.resolve():
        raise SystemExit(f"imported {roformer.__file__}, not the upstream tree")

    upstream_forward = roformer.Attend.forward

    def explicit_mask(query: int, key: int, window: int) -> torch.Tensor:
        distance = torch.arange(query)[:, None] - torch.arange(key)[None, :]
        return (distance >= 0) & (distance <= window)

    def attend(self, q, k, v, use_kv_cache=False):
        if self.sw_attention_window_size and not use_kv_cache:
            mask = explicit_mask(q.size(-2), k.size(-2), self.sw_attention_window_size)
            return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return upstream_forward(self, q, k, v, use_kv_cache=use_kv_cache)

    from beat_this_live_stream import load_checkpoint
    hyper, state = load_checkpoint(checkpoint)
    window = int(hyper["sw_attention_window_size"])
    mask_check = {"window": window}
    try:
        layer = roformer.Attend(causal_transformer=True, sw_attention_window_size=window)
        n = window * 2 + 128
        block_mask = layer._get_block_mask(n, n, "cpu")
        grid_q, grid_k = torch.arange(n)[:, None], torch.arange(n)[None, :]
        theirs = block_mask.mask_mod(torch.tensor(0), torch.tensor(0), grid_q, grid_k)
        mask_check["frames"] = n
        mask_check["equal"] = bool(torch.equal(theirs, explicit_mask(n, n, window)))
    except Exception as error:  # noqa: BLE001 - recorded, and makes the run inconclusive
        mask_check["equal"] = None
        mask_check["error"] = f"{type(error).__name__}: {error}"[:300]

    roformer.Attend.forward = attend
    model = BeatThis(**{k: hyper[k] for k in inspect.signature(BeatThis).parameters if k in hyper})
    model.load_state_dict(state)        # strict
    return model.eval(), blobs, mask_check


# ---------------------------------------------------------- registered run ----

def _parity_audio() -> np.ndarray:
    frames = SAMPLE_RATE * PARITY_AUDIO_SECONDS
    t = np.arange(frames, dtype=np.float64) / SAMPLE_RATE
    rng = np.random.default_rng(PARITY_AUDIO_SEED)
    audio = (0.20 * np.sin(2 * np.pi * 110.0 * t) + 0.12 * np.sin(2 * np.pi * 440.0 * t + 0.3)
             + 0.01 * rng.standard_normal(frames))
    audio[np.arange(SAMPLE_RATE // 2, frames, SAMPLE_RATE // 2)] += 0.6
    return audio.astype(np.float32)


def _difference(reference: dict, beat: np.ndarray, downbeat: np.ndarray) -> dict:
    out = {}
    for name, observed in (("beat", beat), ("downbeat", downbeat)):
        expected = reference[name][0].numpy()
        if expected.shape != observed.shape:
            raise SystemExit(f"{name} shape differs: {expected.shape} vs {observed.shape}")
        delta = np.abs(expected - observed)
        out[name] = {"max_abs_diff": float(delta.max()), "mean_abs_diff": float(delta.mean()),
                     "worst_frame": int(delta.argmax())}
    out["max_abs_diff"] = max(out["beat"]["max_abs_diff"], out["downbeat"]["max_abs_diff"])
    return out


def _timing(calls: list[float], chunk: int) -> dict:
    ms = np.asarray(calls[10:])            # the first calls include allocation and warm-up
    return {"calls": len(ms), "ms_per_call_median": float(np.median(ms)),
            "ms_per_call_p95": float(np.percentile(ms, 95)),
            "ms_per_frame_median": float(np.median(ms) / chunk)}


def _artifact_for(checkpoint: pathlib.Path) -> tuple[str, dict]:
    manifest_path = REPOSITORY / "models" / "manifest.json"
    artifacts = json.loads(manifest_path.read_text(encoding="utf-8"))["artifacts"]
    found = digest(checkpoint)
    for name in LIVE_ARTIFACTS:
        pinned = (artifacts.get(name) or {}).get("pinned")
        if pinned and found and pinned["sha256"] == found["sha256"]:
            return name, {"manifest": digest(manifest_path), "source_artifact": name,
                          "source_revision": artifacts[name]["source"]["revision"]}
    raise SystemExit(f"{checkpoint} matches no pinned Beat This! Live artifact")


def verify_runtime(checkpoint: pathlib.Path, runtime: pathlib.Path, upstream: pathlib.Path,
                   report_path: pathlib.Path, allow_dirty_diagnostic: bool) -> dict:
    name, contract = _artifact_for(checkpoint)
    run = provenance(REPOSITORY, files={"source_checkpoint": checkpoint, "runtime_onnx": runtime})
    if run["tree_clean"] is not True and not allow_dirty_diagnostic:
        raise SystemExit("parity refused: repository provenance is not clean; commit first or "
                         "use --allow-dirty-diagnostic for a non-acceptance diagnostic")
    try:
        report_path.resolve().relative_to(REPOSITORY.resolve())
    except ValueError:
        pass
    else:
        raise SystemExit("parity report must be written outside the repository")

    torch.set_num_threads(1)
    model, blobs, mask_check = reference_model(upstream, checkpoint)
    step = BeatThisLiveStep.from_checkpoint(checkpoint)
    audio = _parity_audio()
    spect = log_mel_spectrogram(audio)
    with torch.inference_mode():
        reference = model(torch.from_numpy(spect)[None])

    candidates, timing = {}, {}
    session = _session(runtime)
    for chunk in CHUNKS:
        began = time.perf_counter()
        beat, downbeat = stream(step, torch.from_numpy(spect), chunk)
        timing[f"torch_chunk{chunk}"] = {
            "ms_per_frame_mean": 1000 * (time.perf_counter() - began) / spect.shape[0]}
        candidates[f"torch_chunk{chunk}"] = _difference(reference, beat.numpy(), downbeat.numpy())
        beat, downbeat, calls = onnx_stream(session, step, spect, chunk)
        candidates[f"onnx_chunk{chunk}"] = _difference(reference, beat, downbeat)
        timing[f"onnx_chunk{chunk}"] = _timing(calls, chunk)

    worst = max(c["max_abs_diff"] for c in candidates.values())
    passed = worst <= MAX_ACCEPTABLE_DIFF
    conclusive = mask_check.get("equal") is True
    report = {
        "schema": PARITY_SCHEMA,
        "registration": "research/eval/PREREGISTERED_beat_this_live_stream_parity.md",
        "accepted": bool(passed and conclusive and run["tree_clean"] is True),
        "diagnostic_only": run["tree_clean"] is not True,
        "conclusive": conclusive,
        "provenance": run,
        "contract": contract,
        "reference": {"repo": "https://github.com/CPJKU/beat_this_live",
                      "revision": UPSTREAM_REVISION, "blobs": blobs,
                      "flex_attention_replaced_by_explicit_mask": mask_check},
        "input": {
            "kind": "deterministic synthetic audio through project log-mel frontend",
            "sample_rate": SAMPLE_RATE, "seconds": PARITY_AUDIO_SECONDS, "seed": PARITY_AUDIO_SEED,
            "audio_sha256": hashlib.sha256(audio.tobytes()).hexdigest(),
            "spectrogram_sha256": hashlib.sha256(spect.tobytes()).hexdigest(),
            "spectrogram_shape": list(spect.shape),
        },
        "step": {"window": step.shape.window, "label_shift": step.shape.label_shift,
                 "transformer_dim": step.shape.transformer_dim,
                 "state_tensors": len(step.shape.state_shapes()),
                 "state_floats": int(sum(np.prod(s) for _, s in step.shape.state_shapes())),
                 "onnx_opset": OPSET},
        "tolerance": {"metric": "max_abs_diff", "maximum": MAX_ACCEPTABLE_DIFF},
        "candidates": candidates,
        "max_abs_diff": worst,
        "passed": passed,
        "timing_not_gated": {"cpu": _cpu_name(), "threads": 1, **timing},
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    staged = report_path.with_name(f".{report_path.name}.tmp")
    staged.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    staged.replace(report_path)
    verdict = "passed" if passed else "FAILED"
    print(f"{name}: {verdict}, max abs diff {worst:.2e}"
          f"{'' if conclusive else ' (INCONCLUSIVE: reference mask not confirmed)'}")
    for key, value in timing.items():
        print(f"  {key}: {json.dumps(value)}")
    print(f"wrote {report_path} ({'accepted' if report['accepted'] else 'not accepted'})")
    if not passed:
        raise SystemExit(1)
    return report


def _cpu_name() -> str | None:
    try:
        if sys.platform == "win32":
            done = subprocess.run(["powershell", "-NoProfile", "-Command",
                                   "(Get-CimInstance Win32_Processor).Name"],
                                  capture_output=True, text=True, timeout=30)
            return done.stdout.strip() or None
        return pathlib.Path("/proc/cpuinfo").read_text().split("model name")[1].split(":")[1].split("\n")[0].strip()
    except Exception:  # noqa: BLE001 - descriptive field only
        return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("checkpoint", type=pathlib.Path)
    parser.add_argument("target", type=pathlib.Path)
    parser.add_argument("--verify-only", action="store_true",
                        help="run the registered parity instead of exporting")
    parser.add_argument("--upstream", type=pathlib.Path,
                        help="beat_this_live source tree, required by --verify-only")
    parser.add_argument("--report", type=pathlib.Path,
                        help="outside-repository JSON report, required by --verify-only")
    parser.add_argument("--allow-dirty-diagnostic", action="store_true",
                        help="run on a dirty tree but mark the report not accepted")
    args = parser.parse_args(argv)

    if not args.checkpoint.is_file():
        raise SystemExit(f"{args.checkpoint} is not present")
    if args.verify_only:
        if not args.target.is_file():
            raise SystemExit(f"{args.target} is not present")
        if args.report is None or args.upstream is None:
            raise SystemExit("--verify-only requires --upstream and --report")
        verify_runtime(args.checkpoint, args.target, args.upstream, args.report,
                       allow_dirty_diagnostic=args.allow_dirty_diagnostic)
        return 0
    if args.report or args.upstream or args.allow_dirty_diagnostic:
        raise SystemExit("--upstream, --report and --allow-dirty-diagnostic require --verify-only")
    export(args.checkpoint, args.target)
    print(f"wrote {args.target} ({args.target.stat().st_size / 1e6:.2f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
