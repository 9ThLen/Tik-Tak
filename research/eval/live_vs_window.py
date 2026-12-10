"""Beat This! Live, a sliding window of Beat This! small0, and the two together.

Registered in research/eval/PREREGISTERED_live_vs_window.md. Every system feeds
the same LiveTracker through `dump_analysis --live-activation` with a recorded
release schedule (`--activation-emit`), so the systems differ only in the
evidence and in when it arrives.

    python -m eval.live_vs_window splits   --output eval/live_vs_window_splits.json
    python -m eval.live_vs_window activate --cache <dir> --split dev
    python -m eval.live_vs_window window   --cache <dir> --binary <dump_analysis> --output <json>
    python -m eval.live_vs_window tune     --cache <dir> --binary <dump_analysis> --system live --output <json>
    python -m eval.live_vs_window evaluate --cache <dir> --binary <dump_analysis> --frozen <json> --output <json>

(run from research/, like the other eval modules)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from typing import Any

import numpy as np

RESEARCH = pathlib.Path(__file__).resolve().parents[1]
REPOSITORY = RESEARCH.parent
for path in (RESEARCH, REPOSITORY / "models"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from eval.analysis import Estimate  # noqa: E402
from eval.beat_this_onnx import SAMPLE_RATE, log_mel_spectrogram, resample_to_model_rate  # noqa: E402
from eval.live_corpus_benchmark import _score_one, load_corpus  # noqa: E402
from eval.provenance import experiment_provenance  # noqa: E402
from eval.window_schedule import BLOCK, WindowSchedule, build  # noqa: E402

FPS = 50
MEL_HALF_WINDOW = 512 / SAMPLE_RATE
RESAMPLE_ALLOWANCE = 0.020            # added when audio is not at 22,050 Hz
LIVE_COST = 0.0061                    # accepted parity at 525c340: ORT, one core, chunk 1
LIVE_SHIFT = 1                        # beat_this_live predicts one frame ahead
FIRST_PASS = 2.0                      # W_min: the window's first pass, seconds
PAD_FRAMES = 6                        # zero frames either side of a window, as Beat This! does
WINDOW_COST = {4: 0.11, 6: 0.15, 8: 0.21, 10: 0.29}   # p95 small0 ORT one core, 2026-12-07
WINDOW_GEOMETRY = ((4, 0.5), (6, 0.5), (8, 0.5), (6, 1.0), (10, 1.0))
EDGES = (6, 12)
SEEDS = (1, 2, 3)
HOLDOUT_SALT = "tiktak/live-vs-window/holdout/2026-12-07:"
HOLDOUT_PER_GENRE = 20
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 20261207
SYSTEMS = ("live", "window", "both")

# The tracker parameters searched, in the order coordinate descent visits them,
# and the shipped value of each (the starting point and the "untouched" arm).
GRID: dict[str, tuple[float, ...]] = {
    "--live-onset-exponent": (1.0, 2.0, 3.0),
    "--live-observation-gain": (4.5, 9.0, 18.0),
    "--live-prior-rate": (0.4, 0.8, 1.6),
    "--live-prior-centre": (120.0, 150.0),
    "--live-anchor-width": (0.02, 0.05, 0.10),
}
SHIPPED = {"--live-onset-exponent": 3.0, "--live-observation-gain": 9.0,
           "--live-prior-rate": 0.8, "--live-prior-centre": 150.0,
           "--live-anchor-width": 0.02}
PASSES = 2


# ------------------------------------------------------------------ data ----

def gtzan_items(manifest: pathlib.Path, music: pathlib.Path) -> dict[str, dict]:
    return {item["name"]: item for item in load_corpus(manifest, music, False, {"gtzan"})}


def p1b0_tracks(p1b0: pathlib.Path) -> list[str]:
    session = json.loads((p1b0 / "result_beat_this.json").read_text(encoding="utf-8"))
    return sorted({record["track"] for record in session["records"]})


def readable(item: dict) -> bool:
    import soundfile

    try:
        info = soundfile.info(str(item["audio"]))
    except Exception:  # noqa: BLE001 - an unreadable file is excluded, by rule
        return False
    if info.frames / info.samplerate < 10.0:
        return False
    from eval.live_corpus_benchmark import load_reference_beats
    try:
        return len(load_reference_beats(item["annotation"])) >= 8
    except Exception:  # noqa: BLE001
        return False


def make_splits(items: dict[str, dict], p1b0: list[str]) -> dict:
    eligible = sorted(name for name, item in items.items() if readable(item))
    excluded = sorted(set(items) - set(eligible))
    dev = [n for n in eligible if int(n.split(".")[1]) % 10 == 0]
    rest = [n for n in eligible if n not in set(dev) | set(p1b0)]
    holdout = []
    for genre in sorted({n.split(".")[0] for n in rest}):
        ranked = sorted((n for n in rest if n.startswith(genre + ".")),
                        key=lambda n: hashlib.sha256((HOLDOUT_SALT + n).encode()).hexdigest())
        holdout += sorted(ranked[:HOLDOUT_PER_GENRE])
    assert not set(dev) & set(holdout) and not set(holdout) & set(p1b0)
    return {"rule": {"dev": "GTZAN excerpt number divisible by 10",
                     "holdout": f"per genre, first {HOLDOUT_PER_GENRE} by sha256('{HOLDOUT_SALT}' + name)"
                                " among eligible excerpts outside dev and P1-B0",
                     "eligible": "readable audio of at least 10 s and at least 8 annotated beats"},
            "dev": dev, "holdout": holdout, "p1b0": p1b0, "excluded": excluded}


def room_cases(p1b0: pathlib.Path, items: dict[str, dict]) -> list[dict]:
    """The aligned P1-B0 takes, each scored against its excerpt's annotation."""
    session = json.loads((p1b0 / "result_beat_this.json").read_text(encoding="utf-8"))
    cases, seen = [], set()
    for record in session["records"]:
        if not record["aligned"]:
            continue
        item = items[record["track"]]
        for tag, group in ((f"{record['level']}__{record['distance']}__{record['device']}", "room"),
                           (f"{record['level']}__loopback", "loopback")):
            name = f"{record['track']}__{tag}"
            if name in seen:
                continue
            seen.add(name)
            cases.append(dict(item, name=name, song=record["track"], group=group,
                              audio=p1b0 / "aligned_beat_this" / f"{name}.wav"))
    return sorted(cases, key=lambda c: c["name"])


# ------------------------------------------------------------ activations ----

def load_audio(path: pathlib.Path) -> tuple[np.ndarray, int, int]:
    """(mono at 22,050 Hz, original rate, original sample count)."""
    import soundfile

    samples, rate = soundfile.read(str(path), dtype="float64", always_2d=True)
    mono = samples.mean(axis=1)
    return resample_to_model_rate(mono, float(rate)), int(rate), len(mono)


def frontend_future(rate: int) -> float:
    return MEL_HALF_WINDOW + (0.0 if rate == SAMPLE_RATE else RESAMPLE_ALLOWANCE)


class Models:
    def __init__(self, live: pathlib.Path, small: pathlib.Path) -> None:
        import torch
        from beat_this.inference import load_model
        from beat_this_live_stream import BeatThisLiveStep

        self.torch = torch
        self.live = BeatThisLiveStep.from_checkpoint(live)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.small = load_model(str(small), device=self.device).eval()

    def live_logits(self, mel: np.ndarray) -> np.ndarray:
        from beat_this_live_stream import stream
        beat, _ = stream(self.live, self.torch.from_numpy(mel), chunk=500)
        return beat.numpy().astype(np.float32)

    def window_passes(self, mel: np.ndarray, samples: int, rate: int,
                      window: int, hop: float) -> dict[str, np.ndarray]:
        """Every pass of one (W, h) geometry: its frame range and its logits.

        Independent of E and of the processing deadline, which only decide which
        of these frames are delivered and when; so one cache serves all of them.
        """
        torch = self.torch
        geometry = WindowSchedule(window_sec=window, hop_sec=hop, edge_frames=0,
                                  processing_sec=0, first_window_sec=FIRST_PASS,
                                  frontend_future_sec=frontend_future(rate))
        oldest, newest, chunks = [], [], []
        k = 0
        with torch.inference_mode():
            # The same exact comparison window_schedule.build makes, so the cache
            # and the delivery agree on how many passes there are.
            while geometry.pass_time(k) <= Fraction(samples, rate):
                top = min(geometry.newest_frame(k), len(mel) - 1)
                bottom = max(0, top - geometry.window_frames + 1)
                if top >= 0:
                    piece = np.pad(mel[bottom:top + 1], ((PAD_FRAMES, PAD_FRAMES), (0, 0)))
                    out = self.small(torch.from_numpy(piece)[None].to(self.device))
                    chunks.append(out["beat"][0, PAD_FRAMES:-PAD_FRAMES].float().cpu().numpy())
                else:
                    chunks.append(np.zeros(0, np.float32))
                oldest.append(bottom)
                newest.append(top)
                k += 1
        return {"oldest": np.asarray(oldest), "newest": np.asarray(newest),
                "offsets": np.cumsum([0] + [len(c) for c in chunks]),
                "logits": np.concatenate(chunks) if chunks else np.zeros(0, np.float32)}


def activate(cases: list[dict], cache: pathlib.Path, models: Models) -> None:
    cache.mkdir(parents=True, exist_ok=True)
    for index, case in enumerate(cases, 1):
        target = cache / f"{case['name']}.npz"
        if target.is_file():
            continue
        mono, rate, samples = load_audio(pathlib.Path(case["audio"]))
        mel = log_mel_spectrogram(mono)
        arrays: dict[str, Any] = {"live": models.live_logits(mel),
                                  "rate": np.array(rate), "samples": np.array(samples)}
        for window, hop in WINDOW_GEOMETRY:
            for key, value in models.window_passes(mel, samples, rate, window, hop).items():
                arrays[f"w{window}_h{hop}_{key}"] = value
        staged = target.with_name(target.stem + ".tmp.npz")
        np.savez(staged, **arrays)
        staged.replace(target)
        if index % 25 == 0 or index == len(cases):
            print(f"activated {index}/{len(cases)}", flush=True)


# --------------------------------------------------------------- systems ----

def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x.astype(np.float64)))


def release_block(seconds: float, rate: int) -> int:
    return max(1, math.ceil(seconds * rate / BLOCK - 1e-9))


def live_stream(data) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    logits, rate = data["live"], int(data["rate"])
    index = np.arange(len(logits))
    times = (index + LIVE_SHIFT) / FPS
    available = index / FPS + frontend_future(rate) + LIVE_COST
    emit = np.array([release_block(t, rate) for t in available])
    return sigmoid(logits), times, emit


def window_schedule(window: int, hop: float, edge: int, rate: int) -> WindowSchedule:
    return WindowSchedule(window_sec=window, hop_sec=hop, edge_frames=edge,
                          processing_sec=Fraction(repr(WINDOW_COST[window])),
                          first_window_sec=FIRST_PASS,
                          frontend_future_sec=Fraction(repr(frontend_future(rate))))


def _passes(data, prefix: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(oldest frame, offsets, concatenated logits) of every pass, read once.

    An NpzFile decompresses an array again on every subscript, so reading these
    per frame cost more than the tracker run itself.
    """
    return (np.asarray(data[f"{prefix}_oldest"]), np.asarray(data[f"{prefix}_offsets"]),
            np.asarray(data[f"{prefix}_logits"]))


def window_stream(data, window: int, hop: float, edge: int):
    rate, samples = int(data["rate"]), int(data["samples"])
    oldest, offsets, logits = _passes(data, f"w{window}_h{hop}")
    delivery = build(len(data["live"]), samples, rate, window_schedule(window, hop, edge, rate))
    values = np.array([sigmoid(logits[offsets[k] + frame - oldest[k]])
                       for frame, k in zip(delivery.frames, delivery.passes)])
    return values, np.asarray(delivery.times()), np.asarray(delivery.emit), delivery


MIN_TEMPO_PEAKS = 6            # five intervals
TEMPO_AGREEMENT = 0.10         # an interval agrees within this fraction of the median
MIN_TEMPO_AGREEING = 0.5       # and at least this share of intervals must agree


def window_tempo(logits: np.ndarray) -> float | None:
    """60 / median interval between confident local maxima of one pass.

    None unless the pass is sure of it: at least six peaks, and at least half
    the intervals within 10% of their median. A short window that caught every
    other beat would otherwise hand the tracker the wrong octave with
    authority, which is the one thing this arm exists to prevent.
    """
    p = sigmoid(logits)
    peaks = [i for i in range(len(p))
             if p[i] > 0.5 and p[i] == p[max(0, i - 3):i + 4].max()]
    peaks = [i for j, i in enumerate(peaks) if j == 0 or i - peaks[j - 1] > 1]
    if len(peaks) < MIN_TEMPO_PEAKS:
        return None
    intervals = np.diff(peaks).astype(np.float64)
    median = float(np.median(intervals))
    if np.mean(np.abs(intervals - median) <= TEMPO_AGREEMENT * median) < MIN_TEMPO_AGREEING:
        return None
    return 60.0 * FPS / median


def octave_schedule(data, window: int, hop: float, edge: int) -> list[tuple[float, float, float]]:
    """(onset, close, bpm): each pass's tempo, from its release to the next pass's."""
    rate, samples = int(data["rate"]), int(data["samples"])
    oldest, offsets, logits = _passes(data, f"w{window}_h{hop}")
    schedule = window_schedule(window, hop, edge, rate)
    end = samples / rate
    rows = []
    for k in range(len(oldest)):
        piece = logits[offsets[k]:offsets[k + 1]]
        usable = piece[:max(0, len(piece) - edge)]
        bpm = window_tempo(usable)
        released = release_block(float(schedule.pass_time(k) + schedule.processing_sec), rate)
        rows.append((released * BLOCK / rate, bpm))
    intervals = []
    for (onset, bpm), following in zip(rows, rows[1:] + [(end + 1.0, None)]):
        close = min(following[0], end + 1.0)
        if bpm is not None and close > onset:
            intervals.append((onset, close, bpm))
    return intervals


# ---------------------------------------------------------------- replay ----

def config_key(system: str, window: dict | None, params: dict) -> str:
    return json.dumps({"system": system, "window": window, "params": params}, sort_keys=True)


def activation_flags(folder: pathlib.Path, values, times, emit) -> list[str]:
    """Write one replay's values, timestamps and release blocks; their flags."""
    np.savetxt(folder / "values.txt", values, fmt="%.9g")
    np.savetxt(folder / "times.txt", times, fmt="%.9f")
    np.savetxt(folder / "emit.txt", emit, fmt="%d")
    return ["--live-activation", str(folder / "values.txt"),
            "--activation-times", str(folder / "times.txt"),
            "--activation-emit", str(folder / "emit.txt"),
            "--activation-model-timing", "--activation-fps", str(FPS)]


def replay(binary: pathlib.Path, case: dict, cache: pathlib.Path, system: str,
           window: dict | None, params: dict, seed: int) -> dict:
    def inputs(folder: pathlib.Path) -> list[str]:
        if system == "beatnet":
            return ["--live", "--live-model", str(window["model"])]
        extra: list[str] = []
        with np.load(cache / f"{case['name']}.npz") as data:
            if system == "window":
                values, times, emit, _ = window_stream(data, **window)
            else:
                values, times, emit = live_stream(data)
            if system == "both":
                rows = octave_schedule(data, **window)
                if rows:
                    np.savetxt(folder / "octave.txt", np.asarray(rows), fmt="%.9f")
                    extra = ["--live-anchor-veto", str(folder / "octave.txt")]
        return extra + activation_flags(folder, values, times, emit)

    return replay_with(binary, case, params, seed, inputs)


def replay_with(binary: pathlib.Path, case: dict, params: dict, seed: int, inputs) -> dict:
    """Run dump_analysis on one case and score it.

    `inputs(folder)` writes whatever the replay needs into a scratch folder and
    returns the flags that hand it over; they follow the tracker parameters.
    """
    command = [str(binary), str(case["audio"]), "--live-sample-hz", "50",
               "--live-rng-seed", str(seed)]
    for flag, value in params.items():
        command += [flag, repr(float(value))]
    with tempfile.TemporaryDirectory() as directory:
        command += inputs(pathlib.Path(directory))
        done = subprocess.run(command, capture_output=True, text=True, encoding="utf-8",
                              errors="replace", check=False)
    if done.returncode != 0:
        raise RuntimeError(f"{case['name']}: {done.stderr.strip()[:300]}")
    payload = json.loads(done.stdout)
    item = {k: case[k] for k in ("corpus", "name", "audio", "annotation", "annotated")}
    scored = _score_one(item, "model", binary, None, estimate=Estimate.from_json(payload))
    keep = ("f_measure", "cmlt", "amlt", "p70", "r70", "usable", "usable_any_octave",
            "first_beat_at", "worst_wrong_octave_sec", "correct_share_of_eligible")
    row = {k: scored.get(k) for k in keep}
    row.update(name=case["name"], seed=seed, ok=bool(scored.get("ok", True)),
               # What the tracker ran with, which a flag does not always set:
               # resolveFilter floors it (None from binaries before 2026-12-10).
               live_beat_window=payload.get("live_beat_window"))
    return row


def run_grid(binary, cases, cache, system, window, params, workers=4,
             runner=None) -> list[dict]:
    """Every case under every seed; `runner` replaces `replay` for other studies."""
    runner = runner or replay
    jobs = [(case, seed) for case in cases for seed in SEEDS]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(lambda job: runner(binary, job[0], cache, system, window,
                                                params, job[1]), jobs))


def per_excerpt(rows: list[dict], metric: str, key: str = "name") -> dict[str, float]:
    grouped: dict[str, list[float]] = {}
    for row in rows:
        value = row.get(metric)
        if value is None or (isinstance(value, float) and math.isnan(value)):
            value = 0.0
        grouped.setdefault(row[key], []).append(float(value))
    return {name: float(np.mean(values)) for name, values in grouped.items()}


def summary(rows: list[dict]) -> dict:
    f = per_excerpt(rows, "f_measure")
    usable = per_excerpt(rows, "usable")
    return {"n": len(f), "mean_f": float(np.mean(list(f.values()))),
            "usable": float(np.mean(list(usable.values()))),
            "failed_runs": sum(not row["ok"] for row in rows)}


# ------------------------------------------------------------- selection ----

def select_window(binary, cases, cache) -> dict:
    results = []
    for window, hop in WINDOW_GEOMETRY:
        for edge in EDGES:
            config = {"window": window, "hop": hop, "edge": edge}
            rows = run_grid(binary, cases, cache, "window", config, {})
            results.append({"window": config, **summary(rows)})
            print(json.dumps(results[-1]), flush=True)
    best = max(results, key=lambda r: (r["mean_f"], r["usable"]))
    return {"candidates": results, "chosen": best["window"]}


def tune(binary, cases, cache, system, window, runner=None) -> dict:
    params = dict(SHIPPED)
    tried: dict[str, dict] = {}

    def evaluate(candidate: dict) -> dict:
        key = config_key(system, window, candidate)
        if key not in tried:
            rows = run_grid(binary, cases, cache, system, window, candidate, runner=runner)
            tried[key] = {"params": dict(candidate), **summary(rows)}
            print(json.dumps({"system": system, **tried[key]}), flush=True)
        return tried[key]

    def rank(result: dict):
        changed = sum(result["params"][k] != SHIPPED[k] for k in SHIPPED)
        return (result["mean_f"], result["usable"], -changed)

    best = evaluate(params)
    for _ in range(PASSES):
        before = dict(best["params"])
        for flag, values in GRID.items():
            for value in values:
                evaluate({**best["params"], flag: value})
            best = max((r for r in tried.values()
                        if all(r["params"][k] == best["params"][k] for k in GRID if k != flag)),
                       key=rank)
        if best["params"] == before:
            break
    return {"system": system, "window": window, "shipped": tried[config_key(system, window, SHIPPED)],
            "chosen": best, "tried": list(tried.values())}


# ------------------------------------------------------------ statistics ----

def paired(a: dict[str, float], b: dict[str, float], seed: int = BOOTSTRAP_SEED) -> dict:
    names = sorted(set(a) & set(b))
    d = np.array([a[n] - b[n] for n in names])
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(d), size=(BOOTSTRAP_RESAMPLES, len(d)))
    means = d[draws].mean(axis=1)
    p = 2 * min(float((means <= 0).mean()), float((means >= 0).mean()))
    return {"n": len(names), "difference": float(d.mean()),
            "ci95": [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))],
            "p": min(1.0, p)}


def holm(results: dict[str, dict], alpha: float = 0.05) -> None:
    order = sorted(results, key=lambda k: results[k]["p"])
    m = len(order)
    blocked = False
    for i, key in enumerate(order):
        threshold = alpha / (m - i)
        significant = not blocked and results[key]["p"] <= threshold
        blocked = blocked or not significant
        results[key]["holm_significant"] = significant


# ------------------------------------------------------------------ main ----

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("splits", "activate", "window", "tune", "evaluate"))
    parser.add_argument("--manifest", type=pathlib.Path,
                        default=REPOSITORY / "music" / "ground-truth" / "manifest.csv")
    parser.add_argument("--music", type=pathlib.Path, default=REPOSITORY / "music")
    parser.add_argument("--p1b0", type=pathlib.Path, default=REPOSITORY / "music" / "replay-p1b0")
    parser.add_argument("--splits", type=pathlib.Path,
                        default=RESEARCH / "eval" / "live_vs_window_splits.json")
    parser.add_argument("--cache", type=pathlib.Path)
    parser.add_argument("--binary", type=pathlib.Path)
    parser.add_argument("--live", type=pathlib.Path, default=REPOSITORY / "models" / "beat_this_live.ckpt")
    parser.add_argument("--small", type=pathlib.Path, default=REPOSITORY / "models" / "beat_this_small.ckpt")
    parser.add_argument("--beatnet", type=pathlib.Path, default=REPOSITORY / "models" / "beatnet_model_1.ttw")
    parser.add_argument("--split", choices=("dev", "holdout", "room"))
    parser.add_argument("--system", choices=SYSTEMS)
    parser.add_argument("--window-choice", type=pathlib.Path)
    parser.add_argument("--frozen", nargs="+", type=pathlib.Path)
    parser.add_argument("--output", type=pathlib.Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)

    items = gtzan_items(args.manifest, args.music)
    if args.command == "splits":
        splits = make_splits(items, p1b0_tracks(args.p1b0))
        args.output.write_text(json.dumps(splits, indent=1) + "\n", encoding="utf-8")
        print({k: len(v) for k, v in splits.items() if isinstance(v, list)})
        return 0

    splits = json.loads(args.splits.read_text(encoding="utf-8"))
    def cases_of(split: str) -> list[dict]:
        if split == "room":
            return room_cases(args.p1b0, items)
        return [dict(items[n], group=split) for n in splits[split]]

    if args.command == "activate":
        activate(cases_of(args.split), args.cache, Models(args.live, args.small))
        return 0

    started = time.time()
    provenance = experiment_provenance(REPOSITORY, files={"binary": args.binary,
                                                          "splits": args.splits})
    if args.command == "window":
        result = select_window(args.binary, cases_of("dev"), args.cache)
    elif args.command == "tune":
        window = None
        if args.system in ("window", "both"):
            window = json.loads(args.window_choice.read_text(encoding="utf-8"))["result"]["chosen"]
        result = tune(args.binary, cases_of("dev"), args.cache, args.system, window)
    else:
        frozen = [json.loads(p.read_text(encoding="utf-8"))["result"] for p in args.frozen]
        arms = {f"{f['system']}": (f["system"], f["window"], f["chosen"]["params"]) for f in frozen}
        arms.update({f"{f['system']}_shipped": (f["system"], f["window"], dict(SHIPPED))
                     for f in frozen})
        arms["beatnet"] = ("beatnet", {"model": str(args.beatnet)}, {})
        result = {}
        for split in ("holdout", "room"):
            cases = cases_of(split)
            rows = {arm: run_grid(args.binary, cases, args.cache, *spec)
                    for arm, spec in arms.items()}
            key = "song" if split == "room" else "name"
            for arm in rows:
                for row, (case, _) in zip(rows[arm], [(c, s) for c in cases for s in SEEDS]):
                    row["song"], row["group"] = case.get("song", case["name"]), case["group"]
            subsets = {"holdout": {"all": None}, "room": {"room": "room", "loopback": "loopback"}}
            block = {}
            for label, group in subsets[split].items():
                chosen = {arm: [r for r in arm_rows if group is None or r["group"] == group]
                          for arm, arm_rows in rows.items()}
                f = {arm: per_excerpt(r, "f_measure", key) for arm, r in chosen.items()}
                u = {arm: per_excerpt(r, "usable", key) for arm, r in chosen.items()}
                first = {arm: per_excerpt([x for x in r if x["first_beat_at"] is not None],
                                          "first_beat_at", key) for arm, r in chosen.items()}
                contrasts = {f"{a}-{b}": paired(f[a], f[b])
                             for a, b in (("live", "window"), ("live", "both"), ("window", "both"))}
                holm(contrasts)
                block[label] = {
                    "mean_f": {arm: float(np.mean(list(v.values()))) for arm, v in f.items()},
                    "usable": {arm: float(np.mean(list(v.values()))) for arm, v in u.items()},
                    "first_beat_median": {arm: float(np.median(list(v.values()))) if v else None
                                          for arm, v in first.items()},
                    "primary_contrasts": contrasts,
                    "usable_contrasts": {f"{a}-{b}": paired(u[a], u[b])
                                         for a, b in (("live", "window"), ("live", "both"),
                                                      ("window", "both"))},
                    "tuning_gain": {s: paired(f[s], f[f"{s}_shipped"]) for s in SYSTEMS},
                    "n_excerpts": len(next(iter(f.values()))),
                    "failed_runs": {arm: sum(not r["ok"] for r in arm_rows)
                                    for arm, arm_rows in chosen.items()},
                }
            result[split] = {"summary": block, "rows": rows}
        result["frozen"] = {arm: {"system": s, "window": w, "params": p}
                            for arm, (s, w, p) in arms.items()}
    report = {"schema": "tiktak.live_vs_window/v1", "command": args.command,
              "registration": "research/eval/PREREGISTERED_live_vs_window.md",
              "provenance": provenance, "seconds": time.time() - started, "result": result}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=1, default=float) + "\n", encoding="utf-8")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
