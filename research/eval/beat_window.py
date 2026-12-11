"""The beat window Beat This! Live's tracker runs with: GTZAN's 0.087 or the phone's 0.05.

Registered in research/eval/PREREGISTERED_beat_window.md. A tracker fed through
`observe()` never runs its spectral-flux ODF, but `LiveTracker::resolveFilter`
still floors the beat window at a frame and a half of that ODF's hop. Through
`dump_analysis` on a 22,050 Hz GTZAN file the floor is 0.087 of a period; on a
48 kHz take, and through the C API at any rate, the window stays at 0.05. Every
GTZAN number for Beat This! Live was therefore measured with a tracker the phone
does not run. This replays live_k4 (the owner's choice) under both windows,
with everything else held.

    python -m eval.beat_window evaluate --cache <live_vs_zero cache> \
        --binary <dump_analysis> --frozen-live <tune_live.json> \
        --registered <live_vs_zero evaluate.json> --output <json>

(run from research/, like the other eval modules)
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np

RESEARCH = pathlib.Path(__file__).resolve().parents[1]
REPOSITORY = RESEARCH.parent
for path in (RESEARCH, REPOSITORY / "models"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from eval.live_vs_window import (BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED, SEEDS,  # noqa: E402
                                 gtzan_items, paired, per_excerpt, room_cases, run_grid)
from eval.live_vs_zero import replay_arm  # noqa: E402
from eval.provenance import experiment_provenance  # noqa: E402

STREAM = "live_k4"

# resolveFilter's floor for a 512-sample hop at 22,050 Hz and a 150 BPM prior
# centre, in the same operations and order as the C++, so that passing it as
# the window reproduces the floor to the last bit rather than to a rounding.
GTZAN_WINDOW = 1.5 * (512 / 22050) / (60 / 150)
PHONE_WINDOW = 0.05

ARMS = {
    "gtzan": {"--live-beat-window": GTZAN_WINDOW},
    "phone": {"--live-capture-config": 1.0},
}
EXPECTED_WINDOW = {"gtzan": GTZAN_WINDOW, "phone": PHONE_WINDOW}

MARGIN = 0.01          # non-inferiority margin in mean F, phone against gtzan
USABLE_GUARD = 0.02    # the phone's usable rate may be at most this far below
SCORED = ("f_measure", "cmlt", "amlt", "usable", "usable_any_octave", "first_beat_at")


def noninferior(a: dict[str, float], b: dict[str, float], margin: float = MARGIN) -> dict:
    """a against b: paired bootstrap of the mean difference, one-sided at -margin."""
    names = sorted(set(a) & set(b))
    d = np.array([a[n] - b[n] for n in names])
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    means = d[rng.integers(0, len(d), size=(BOOTSTRAP_RESAMPLES, len(d)))].mean(axis=1)
    return {"n": len(names), "difference": float(d.mean()),
            "ci95": [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))],
            "p": float((means <= -margin).mean())}


def decide(block: dict, alpha: float = 0.025) -> dict:
    """Keep the phone's window if it is non-inferior and inside the usable guard."""
    test = block["noninferiority"]
    usable_gap = block["usable"]["phone"] - block["usable"]["gtzan"]
    keep = test["p"] <= alpha and usable_gap >= -USABLE_GUARD
    return {"keep_phone_window": bool(keep), "noninferior": bool(test["p"] <= alpha),
            "usable_gap": float(usable_gap),
            "recommendation": ("keep 0.05: the phone runs what GTZAN measured, within the margin"
                               if keep else
                               "pin the GTZAN window for an observation-fed Beat This! Live")}


def window_check(rows: dict[str, list[dict]]) -> dict:
    """Which windows each arm actually ran with, read from dump_analysis itself."""
    out = {}
    for arm, arm_rows in rows.items():
        seen = sorted({row.get("live_beat_window") for row in arm_rows},
                      key=lambda v: (v is None, v))
        out[arm] = {"windows": seen,
                    "as_registered": seen == [EXPECTED_WINDOW[arm]]}
    return out


def reproduces(rows: list[dict], registered: list[dict]) -> dict:
    """Row-for-row equality with a registered run of the same stream and parameters."""
    index = {(r["name"], r["seed"]): r for r in registered}
    differing = [row["name"] for row in rows
                 if any(row.get(k) != index.get((row["name"], row["seed"]), {}).get(k)
                        for k in SCORED)]
    return {"rows": len(rows), "differing": len(differing), "first": differing[:5]}


def summarise(rows: dict[str, list[dict]], key: str) -> dict:
    f = {arm: per_excerpt(r, "f_measure", key) for arm, r in rows.items()}
    u = {arm: per_excerpt(r, "usable", key) for arm, r in rows.items()}
    return {
        "mean_f": {arm: float(np.mean(list(v.values()))) for arm, v in f.items()},
        "usable": {arm: float(np.mean(list(v.values()))) for arm, v in u.items()},
        "f_contrast": paired(f["phone"], f["gtzan"]),
        "usable_contrast": paired(u["phone"], u["gtzan"]),
        "noninferiority": noninferior(f["phone"], f["gtzan"]),
        "n": len(f["gtzan"]),
        "failed_runs": {arm: sum(not r["ok"] for r in rs) for arm, rs in rows.items()},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("evaluate",))
    parser.add_argument("--manifest", type=pathlib.Path,
                        default=REPOSITORY / "music" / "ground-truth" / "manifest.csv")
    parser.add_argument("--music", type=pathlib.Path, default=REPOSITORY / "music")
    parser.add_argument("--p1b0", type=pathlib.Path, default=REPOSITORY / "music" / "replay-p1b0")
    parser.add_argument("--splits", type=pathlib.Path,
                        default=RESEARCH / "eval" / "live_vs_window_splits.json")
    parser.add_argument("--fresh", type=pathlib.Path,
                        default=RESEARCH / "eval" / "live_vs_zero_splits.json")
    parser.add_argument("--cache", type=pathlib.Path, required=True)
    parser.add_argument("--binary", type=pathlib.Path, required=True)
    parser.add_argument("--frozen-live", type=pathlib.Path, required=True)
    parser.add_argument("--registered", type=pathlib.Path, required=True,
                        help="live_vs_zero evaluate.json, whose live_k4 rows each arm "
                             "must reproduce where its window is the one that ran there")
    parser.add_argument("--output", type=pathlib.Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)

    items = gtzan_items(args.manifest, args.music)
    splits = json.loads(args.splits.read_text(encoding="utf-8"))
    splits["fresh"] = json.loads(args.fresh.read_text(encoding="utf-8"))["fresh"]
    frozen = json.loads(args.frozen_live.read_text(encoding="utf-8"))["result"]["chosen"]["params"]
    registered = json.loads(args.registered.read_text(encoding="utf-8"))["result"]

    def cases_of(split: str) -> list[dict]:
        if split == "room":
            return room_cases(args.p1b0, items)
        return [dict(items[n], group=split) for n in splits[split]]

    started = time.time()
    provenance = experiment_provenance(REPOSITORY, files={
        "binary": args.binary, "splits": args.splits, "fresh": args.fresh,
        "frozen_live": args.frozen_live, "registered": args.registered})
    result: dict = {"stream": STREAM, "frozen_live": frozen,
                    "arms": {arm: {**frozen, **extra} for arm, extra in ARMS.items()}}
    for split in ("fresh", "holdout", "room"):
        cases = cases_of(split)
        rows = {arm: run_grid(args.binary, cases, args.cache, STREAM, None, params,
                              workers=args.workers, runner=replay_arm)
                for arm, params in result["arms"].items()}
        for arm_rows in rows.values():
            for row, (case, _) in zip(arm_rows, [(c, s) for c in cases for s in SEEDS]):
                row["song"], row["group"] = case.get("song", case["name"]), case["group"]
        # The registered run's window was GTZAN's on GTZAN and the phone's in the room.
        same = "phone" if split == "room" else "gtzan"
        block: dict = {"windows": window_check(rows),
                       "reproduces_registered": {same: reproduces(rows[same],
                                                                  registered[split]["rows"][STREAM])}}
        if split == "room":
            block["summary"] = {group: summarise({a: [r for r in rs if r["group"] == group]
                                                  for a, rs in rows.items()}, "song")
                                for group in ("room", "loopback")}
        else:
            block["summary"] = summarise(rows, "name")
            if split == "fresh":
                block["decision"] = decide(block["summary"])
        result[split] = block
        print(split, json.dumps({k: v for k, v in block.items() if k != "summary"},
                                default=float)[:400], flush=True)
        block["rows"] = rows
    report = {"schema": "tiktak.beat_window/v1", "command": args.command,
              "registration": "research/eval/PREREGISTERED_beat_window.md",
              "provenance": provenance, "seconds": time.time() - started, "result": result}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=1, default=float) + "\n", encoding="utf-8")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
