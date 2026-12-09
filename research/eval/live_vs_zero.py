"""Beat This! Live or Live Zero, a frame at a time or in chunks, in front of LiveTracker.

Registered in research/eval/PREREGISTERED_live_vs_zero.md. The replay is the
live-vs-window study's: each arm hands its frame values, timestamps and release
blocks to `dump_analysis --live-activation`, so the arms differ only in the
network that made the values and in when each frame is released.

    python -m eval.live_vs_zero splits   --output eval/live_vs_zero_splits.json
    python -m eval.live_vs_zero cost     --output <json>
    python -m eval.live_vs_zero activate --cache <dir> --live-cache <dir> --split dev
    python -m eval.live_vs_zero tune     --cache <dir> --binary <dump_analysis> --output <json>
    python -m eval.live_vs_zero evaluate --cache <dir> --binary <dump_analysis> \
        --frozen-live <tune_live.json> --frozen-zero <tune_zero.json> --output <json>

(run from research/, like the other eval modules)
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import time

import numpy as np

RESEARCH = pathlib.Path(__file__).resolve().parents[1]
REPOSITORY = RESEARCH.parent
for path in (RESEARCH, REPOSITORY / "models"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from eval.beat_this_onnx import log_mel_spectrogram  # noqa: E402
from eval.live_vs_window import (BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED, FPS, SEEDS,  # noqa: E402
                                 SHIPPED, activation_flags, frontend_future, gtzan_items,
                                 holm, load_audio, paired, per_excerpt, release_block,
                                 replay_with, room_cases, run_grid, sigmoid, tune)
from eval.provenance import experiment_provenance  # noqa: E402

# label_shift: logits at frame t are the beat at frame t + shift (models/README.md).
MODELS = {
    "live": {"shift": 1, "checkpoint": "beat_this_live.ckpt", "onnx": "beat_this_live_step.onnx"},
    "zero": {"shift": 3, "checkpoint": "beat_this_live_zero.ckpt",
             "onnx": "beat_this_live_zero_step.onnx"},
}
CHUNKS = (1, 2, 4)
ARMS = tuple(f"{model}_k{chunk}" for model in MODELS for chunk in CHUNKS)
REFERENCE = "live_k1"

# p95 seconds per step call, onnxruntime 1.28, one thread, IoBinding with two
# state sets swapped (as BeatThisLiveSession does), i5-9300H, measured by `cost`
# at bbb2e6b on 2026-12-09 (median of three runs over gtzan blues.00000).
COST = {
    ("live", 1): 0.0096, ("live", 2): 0.0096, ("live", 4): 0.0081,
    ("zero", 1): 0.0050, ("zero", 2): 0.0048, ("zero", 4): 0.0068,
}

MARGIN = 0.02          # non-inferiority margin in mean F
ALPHA = 0.025          # one-sided, Holm across the five arms against the reference
USABLE_GUARD = 0.05    # an arm this far below the reference's usable rate is not chosen
COST_REPEATS = 3
COST_WARMUP = 10


def parse_arm(arm: str) -> tuple[str, int]:
    model, chunk = arm.split("_k")
    return model, int(chunk)


def per_frame_cost(arm: str) -> float:
    model, chunk = parse_arm(arm)
    return COST[(model, chunk)] / chunk


# --------------------------------------------------------------- release ----

def chunk_release(frames: int, rate: int, shift: int, cost: float,
                  chunk: int) -> tuple[np.ndarray, np.ndarray]:
    """(timestamps, release blocks) of a stream run `chunk` frames per call.

    Frame i is the beat evidence for (i + shift) / FPS. A call starts when the
    last frame of its chunk is available, i / FPS plus the front end's own
    look-ahead, and its frames are released together `cost` seconds later. A
    final partial chunk is released when its own last frame arrives. With
    chunk 1 this is the live-vs-window study's live release.
    """
    index = np.arange(frames)
    last = np.minimum((index // chunk + 1) * chunk - 1, frames - 1)
    available = last / FPS + frontend_future(rate) + cost
    emit = np.array([release_block(float(t), rate) for t in available], dtype=np.int64)
    return (index + shift) / FPS, emit


def arm_stream(data, arm: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model, chunk = parse_arm(arm)
    logits, rate = data[model], int(data["rate"])
    times, emit = chunk_release(len(logits), rate, MODELS[model]["shift"],
                                COST[(model, chunk)], chunk)
    return sigmoid(logits), times, emit


def replay_arm(binary, case, cache, system, window, params, seed) -> dict:
    """`run_grid`'s runner: `system` is an arm name, `window` is unused."""
    def inputs(folder: pathlib.Path) -> list[str]:
        with np.load(cache / f"{case['name']}.npz") as data:
            values, times, emit = arm_stream(data, system)
        return activation_flags(folder, values, times, emit)

    return replay_with(binary, case, params, seed, inputs)


# ------------------------------------------------------------------ cost ----

def _session(path: pathlib.Path):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def time_stream(session, spect: np.ndarray, chunk: int) -> list[float]:
    """Seconds per call over a whole spectrogram, state kept in ORT values.

    Two state sets are bound and swapped after every call, so no state is
    copied, as in core/src/ml/beat_this_live_session.cpp.
    """
    import onnxruntime as ort

    names = [i.name for i in session.get_inputs()]
    shapes = {i.name: i.shape for i in session.get_inputs()}
    states = [n for n in names if n.startswith("in_")]
    current = [ort.OrtValue.ortvalue_from_numpy(np.zeros(shapes[n], np.float32)) for n in states]
    following = [ort.OrtValue.ortvalue_from_numpy(np.zeros(shapes[n], np.float32)) for n in states]
    binding = session.io_binding()
    calls = []
    for start in range(0, spect.shape[0] - chunk + 1, chunk):
        piece = np.ascontiguousarray(spect[None, start:start + chunk])
        began = time.perf_counter()
        binding.clear_binding_inputs()
        binding.clear_binding_outputs()
        binding.bind_cpu_input("spect", piece)
        binding.bind_cpu_input("position", np.array([start], np.int64))
        for name, value in zip(states, current):
            binding.bind_ortvalue_input(name, value)
        for name, value in zip(states, following):
            binding.bind_ortvalue_output("out_" + name[3:], value)
        binding.bind_output("beat")
        binding.bind_output("downbeat")
        session.run_with_iobinding(binding)
        calls.append(time.perf_counter() - began)
        current, following = following, current
    return calls


def measure_cost(spect: np.ndarray) -> dict:
    out = {}
    for model, spec in MODELS.items():
        session = _session(REPOSITORY / "models" / spec["onnx"])
        for chunk in CHUNKS:
            p95, median = [], []
            for _ in range(COST_REPEATS):
                calls = np.asarray(time_stream(session, spect, chunk)[COST_WARMUP:])
                p95.append(float(np.percentile(calls, 95)))
                median.append(float(np.median(calls)))
            out[f"{model}_k{chunk}"] = {
                "p95_per_call_sec": float(np.median(p95)), "median_per_call_sec": float(np.median(median)),
                "p95_runs": p95, "median_runs": median, "calls_per_run": len(calls)}
            print(model, chunk, out[f"{model}_k{chunk}"], flush=True)
    return out


# ------------------------------------------------------------ activations ----

def fresh_split(items: dict[str, dict], earlier: dict) -> dict:
    """Every GTZAN excerpt no earlier split has touched: the primary set here.

    The live-vs-window Holdout has already scored Live at chunk 1, so it is
    reported, but the decision is taken on excerpts no arm has seen.
    """
    used = set(earlier["dev"]) | set(earlier["holdout"]) | set(earlier["p1b0"]) \
        | set(earlier["excluded"])
    fresh = sorted(set(items) - used)
    return {"rule": "every GTZAN excerpt outside live_vs_window_splits.json's dev, holdout, "
                    "p1b0 and excluded lists",
            "fresh": fresh}


def activate(cases: list[dict], cache: pathlib.Path, live_cache: pathlib.Path) -> dict:
    """Zero's whole-file logits beside Live's.

    Where the live-vs-window cache already holds Live's logits they are copied,
    so chunk 1 replays exactly what that study replayed, and the recomputed
    ones only check that the spectrogram here is the one they came from.
    Elsewhere the recomputed logits are stored.
    """
    import torch
    from beat_this_live_stream import BeatThisLiveStep, stream

    steps = {m: BeatThisLiveStep.from_checkpoint(REPOSITORY / "models" / s["checkpoint"])
             for m, s in MODELS.items()}
    cache.mkdir(parents=True, exist_ok=True)
    worst, copied = 0.0, 0
    for index, case in enumerate(cases, 1):
        target = cache / f"{case['name']}.npz"
        if target.is_file():
            continue
        mono, rate, samples = load_audio(pathlib.Path(case["audio"]))
        mel = torch.from_numpy(log_mel_spectrogram(mono))
        with torch.inference_mode():
            live = stream(steps["live"], mel, chunk=500)[0].numpy().astype(np.float32)
            zero = stream(steps["zero"], mel, chunk=500)[0].numpy().astype(np.float32)
        earlier = live_cache / f"{case['name']}.npz" if live_cache else None
        if earlier is not None and earlier.is_file():
            with np.load(earlier) as old:
                cached = np.asarray(old["live"])
                if cached.shape != live.shape or int(old["rate"]) != rate \
                        or int(old["samples"]) != samples:
                    raise RuntimeError(f"{case['name']}: the cache describes other audio")
            worst = max(worst, float(np.abs(cached - live).max()))
            live, copied = cached, copied + 1
        staged = target.with_name(target.stem + ".tmp.npz")
        np.savez(staged, live=live, zero=zero, rate=np.array(rate), samples=np.array(samples))
        staged.replace(target)
        if index % 25 == 0 or index == len(cases):
            print(f"activated {index}/{len(cases)}; cached Live matched within {worst:.2e}",
                  flush=True)
    if worst > 1e-4:
        raise RuntimeError(f"recomputed Live logits differ from the cache by {worst:.2e}")
    return {"live_copied": copied, "live_recomputed_max_abs_diff": worst}


# ------------------------------------------------------------ statistics ----

def noninferior(a: dict[str, float], b: dict[str, float]) -> dict:
    """a against b: paired bootstrap of the mean difference, one-sided at -MARGIN."""
    names = sorted(set(a) & set(b))
    d = np.array([a[n] - b[n] for n in names])
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    means = d[rng.integers(0, len(d), size=(BOOTSTRAP_RESAMPLES, len(d)))].mean(axis=1)
    return {"n": len(names), "difference": float(d.mean()),
            "ci95": [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))],
            "p": float((means <= -MARGIN).mean())}


def choose(mean_f: dict, usable: dict, tests: dict) -> dict:
    """The cheapest arm that is non-inferior and inside the usable guard."""
    eligible = [REFERENCE] + [arm for arm, t in tests.items()
                              if t["holm_significant"]
                              and usable[arm] >= usable[REFERENCE] - USABLE_GUARD]
    chosen = min(eligible, key=per_frame_cost)
    return {"eligible": eligible, "chosen": chosen,
            "guarded_out": [arm for arm, t in tests.items() if t["holm_significant"]
                            and arm not in eligible]}


def summarise(rows: dict[str, list[dict]], key: str, decide: bool) -> dict:
    f = {arm: per_excerpt(r, "f_measure", key) for arm, r in rows.items()}
    u = {arm: per_excerpt(r, "usable", key) for arm, r in rows.items()}
    first = {arm: per_excerpt([x for x in r if x["first_beat_at"] is not None],
                              "first_beat_at", key) for arm, r in rows.items()}
    mean_f = {arm: float(np.mean(list(v.values()))) for arm, v in f.items()}
    usable = {arm: float(np.mean(list(v.values()))) for arm, v in u.items()}
    tests = {arm: noninferior(f[arm], f[REFERENCE]) for arm in ARMS if arm != REFERENCE}
    holm(tests, alpha=ALPHA)
    block = {
        "mean_f": mean_f, "usable": usable,
        "first_beat_median": {arm: float(np.median(list(v.values()))) if v else None
                              for arm, v in first.items()},
        "noninferiority": tests,
        "f_contrasts": {arm: paired(f[arm], f[REFERENCE]) for arm in tests},
        "usable_contrasts": {arm: paired(u[arm], u[REFERENCE]) for arm in tests},
        "n_excerpts": len(f[REFERENCE]),
        "failed_runs": {arm: sum(not r["ok"] for r in arm_rows) for arm, arm_rows in rows.items()},
    }
    if "zero_shipped" in f:
        block["zero_tuning_gain"] = paired(f["zero_k1"], f["zero_shipped"])
    if decide:
        block["decision"] = choose(mean_f, usable, tests)
    return block


# ------------------------------------------------------------------ main ----

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("splits", "cost", "activate", "tune", "evaluate"))
    parser.add_argument("--manifest", type=pathlib.Path,
                        default=REPOSITORY / "music" / "ground-truth" / "manifest.csv")
    parser.add_argument("--music", type=pathlib.Path, default=REPOSITORY / "music")
    parser.add_argument("--p1b0", type=pathlib.Path, default=REPOSITORY / "music" / "replay-p1b0")
    parser.add_argument("--splits", type=pathlib.Path,
                        default=RESEARCH / "eval" / "live_vs_window_splits.json")
    parser.add_argument("--fresh", type=pathlib.Path,
                        default=RESEARCH / "eval" / "live_vs_zero_splits.json")
    parser.add_argument("--cache", type=pathlib.Path)
    parser.add_argument("--live-cache", type=pathlib.Path,
                        help="the live-vs-window cache, whose Live logits are reused")
    parser.add_argument("--binary", type=pathlib.Path)
    parser.add_argument("--split", choices=("dev", "fresh", "holdout", "room"))
    parser.add_argument("--frozen-live", type=pathlib.Path)
    parser.add_argument("--frozen-zero", type=pathlib.Path)
    parser.add_argument("--output", type=pathlib.Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)

    items = gtzan_items(args.manifest, args.music)
    splits = json.loads(args.splits.read_text(encoding="utf-8"))
    if args.command == "splits":
        fresh = fresh_split(items, splits)
        args.output.write_text(json.dumps(fresh, indent=1) + "\n", encoding="utf-8")
        print({"fresh": len(fresh["fresh"])})
        return 0
    if args.fresh.is_file():
        splits["fresh"] = json.loads(args.fresh.read_text(encoding="utf-8"))["fresh"]

    def cases_of(split: str) -> list[dict]:
        if split == "room":
            return room_cases(args.p1b0, items)
        return [dict(items[n], group=split) for n in splits[split]]

    started = time.time()
    if args.command == "cost":
        # Any excerpt serves; the first Dev one, so the choice is not made by eye.
        case = cases_of("dev")[0]
        mono, _, _ = load_audio(pathlib.Path(case["audio"]))
        spect = log_mel_spectrogram(mono).astype(np.float32)
        files = {f"onnx_{m}": REPOSITORY / "models" / s["onnx"] for m, s in MODELS.items()}
        provenance = experiment_provenance(REPOSITORY, files=files)
        result = {"excerpt": case["name"], "frames": len(spect), **measure_cost(spect)}
    elif args.command == "activate":
        provenance = None
        result = activate(cases_of(args.split), args.cache, args.live_cache)
    else:
        if any(value is None for value in COST.values()):
            raise SystemExit("COST is not pinned; run `cost` and register first")
        provenance = experiment_provenance(REPOSITORY, files={"binary": args.binary,
                                                              "splits": args.splits,
                                                              "fresh": args.fresh})
        if args.command == "tune":
            result = tune(args.binary, cases_of("dev"), args.cache, "zero_k1", None,
                          runner=replay_arm)
        else:
            def chosen(path: pathlib.Path) -> dict:
                return json.loads(path.read_text(encoding="utf-8"))["result"]["chosen"]["params"]

            params = {"live": chosen(args.frozen_live), "zero": chosen(args.frozen_zero)}
            arms = {arm: (arm, params[parse_arm(arm)[0]]) for arm in ARMS}
            arms["zero_shipped"] = ("zero_k1", dict(SHIPPED))
            result = {"frozen": {arm: {"stream": s, "params": p} for arm, (s, p) in arms.items()},
                      "per_frame_cost_sec": {arm: per_frame_cost(arm) for arm in ARMS}}
            for split in ("fresh", "holdout", "room"):
                cases = cases_of(split)
                rows = {arm: run_grid(args.binary, cases, args.cache, stream, None, p,
                                      workers=args.workers, runner=replay_arm)
                        for arm, (stream, p) in arms.items()}
                for arm_rows in rows.values():
                    for row, (case, _) in zip(arm_rows, [(c, s) for c in cases for s in SEEDS]):
                        row["song"], row["group"] = case.get("song", case["name"]), case["group"]
                if split != "room":
                    blocks = {"all": summarise(rows, "name", decide=split == "fresh")}
                else:
                    blocks = {group: summarise({a: [r for r in rs if r["group"] == group]
                                                for a, rs in rows.items()}, "song", decide=False)
                              for group in ("room", "loopback")}
                result[split] = {"summary": blocks, "rows": rows}
    report = {"schema": "tiktak.live_vs_zero/v1", "command": args.command,
              "registration": "research/eval/PREREGISTERED_live_vs_zero.md",
              "provenance": provenance, "seconds": time.time() - started, "result": result}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=1, default=float) + "\n", encoding="utf-8")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
