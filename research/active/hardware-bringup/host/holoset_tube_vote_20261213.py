"""Two selected HoloSet D8 passages: replay the app's vote, not its full pipeline.

From the checkout root, run with the configured research Python (NumPy).
Read-only; prints JSON. Inputs are already consumed Development runs. D8's
historical scores use reference-assisted scale, not deployable H3 outputs.
"""
import hashlib
import json
import math
from pathlib import Path

from frozen_fusion_eval_v2 import confirm  # Same per-channel vote as AtomRgbTwoOfThree.


WORK = Path("artifacts.local/work")
TUBE = WORK / "holoset-tube-20261118"
REPLAY = WORK / "holoset-contradiction-20261119/near-exclusion/replay/result.json"
TICKS = 10_000_000  # HoloSet clock, NOT Android elapsedRealtimeNanos.
THRESHOLD = 0.5367
DELAYS_MS = (0, 250, 500, 750)  # Added after the later paired sample. Not measurements.


def run_votes(rows, scores):
    """Reset on a missing depth tick. A present tick without RGB casts no positive vote.

    Only times and D8 outputs enter here. A missing observation isn't a clear path
    label. A false vote after two positives may still leave the channel confirmed.
    """
    raw = [score is not None and score > THRESHOLD for score in scores]
    resets = []
    for i, (prev, cur) in enumerate(zip(rows, rows[1:]), 1):
        dt = (cur["depth_ts"] - prev["depth_ts"]) / TICKS
        # These recordings have 0.200 s depth ticks and occasional 0.400 s gaps.
        # The app uses sequence IDs, not a time cutoff; HoloSet has no H3 IDs.
        if not (0.19 < dt < 0.21 or 0.39 < dt < 0.41):
            raise ValueError(f"Unexpected depth cadence: {dt}")
        if dt > 0.3:
            resets.append(i)
    bounds = [0, *resets, len(rows)]
    voted = [bool(v) for start, end in zip(bounds, bounds[1:]) for v in confirm(raw[start:end])]
    return raw, voted, resets


def timing(row, zero):
    rgb = row.get("rgb_ts")
    ready = max(row["depth_ts"], rgb) if rgb is not None else row["depth_ts"]
    return {"rgb_s": (rgb - zero) / TICKS if rgb is not None else None,
            "paired_s": (ready - zero) / TICKS}


def summarize(rows, scores, zero, crossings):
    raw, voted, resets = run_votes(rows, scores)
    times = [timing(row, zero) for row in rows]
    if any(a["paired_s"] >= b["paired_s"] for a, b in zip(times, times[1:])):
        raise ValueError("Paired times are not chronological")
    result = {"has_score": sum(s is not None for s in scores), "ticks": len(rows),
              "reset_indices": resets}
    for name, flags in (("raw", raw), ("confirmed", voted)):
        indices = [i for i, flag in enumerate(flags) if flag]
        first = times[indices[0]] if indices else None
        remaining = {}
        if first is not None:
            for ms in DELAYS_MS:
                margins = [cross - first["paired_s"] - ms / 1000 for cross in crossings]
                remaining[ms] = [round(min(margins), 6), round(max(margins), 6)]
        result[name] = {"indices": indices, "first": first, "remaining_s": remaining}
    return result


def passage(seq, capture, cases, walk, fits):
    rows = sorted(capture["reports"] + capture["excluded"], key=lambda r: r["depth_ts"])
    if any(row["reason"] != "no_rgb_match" for row in capture["excluded"]):
        raise ValueError("Unreviewed exclusion in replay")
    for row in capture["reports"]:
        if not 0 <= row["baseline"] <= 1 or row["floor_age_s"] < 0:
            raise ValueError("Invalid D8 score or floor time")
        if row["source_rgb_ts"][-1] != row["rgb_ts"] or max(row["source_rgb_ts"]) > row["rgb_ts"]:
            raise ValueError("Inconsistent exposure history")

    # Extended rim fits and review times are ONLY for scoring and aligning
    # historical ablations. Never use them as thresholds, features or triggers.
    if len(fits) != 20 or not all(f["walk"]["within_observed_span"] for f in fits):
        raise ValueError("Missing or extrapolated crossing fits")
    crossings = [f["walk"]["relative_sec"] for f in fits]
    if not all(math.isfinite(t) and t > 0 for t in crossings):
        raise ValueError("Invalid fitted crossing")
    zero = walk["first_alert_rgb_ts"]
    selected = [r for r in rows if "case" in r]
    if ([r["case"] for r in selected] != [r["case"] for r in cases]
            or selected[0]["rgb_ts"] != zero or selected[0]["depth_ts"] != capture["zero_depth_ts"]
            or [(r["rgb_ts"] - zero) / TICKS for r in selected] != walk["alert_relative_s"]):
        raise ValueError("Passage clock mismatch")
    for row, case in zip(selected, cases):
        if (row["depth_ts"] != case["depth_ts"] or row["rgb_ts"] != case["rgb_ts"]
                or abs(row["baseline"] - case["baseline"]) > 0.0001):
            raise ValueError("Score/attribution mismatch")

    dense = [r.get("baseline") for r in rows]
    original = [r["baseline"] if r.get("floor_age_s") == 0 else None for r in rows]
    main = summarize(rows, original, zero, crossings)
    old = capture["original_floor_clock"]["baseline"]
    if main["has_score"] != old["samples"] or len(main["raw"]["indices"]) != old["alarms"]:
        raise ValueError("Original D8 counts differ from the run record")

    # The tube intervention exists for only seven selected positive frames.
    # Start a fresh vote at the first such frame, keep actual intervening ticks.
    clip = rows[rows.index(selected[0]):rows.index(selected[-1])+1]
    if any("case" not in row and "baseline" in row for row in clip):
        raise ValueError("Missing intervention on an interior scored frame")
    matched = {}
    for arm in ("baseline", "outer", "outer_matched", "core"):
        changed = {c["case"]: c["baseline"] if arm == "baseline" else c["arms"][arm]["scores"]["all"]
                   for c in cases}
        if not all(0 <= s <= 1 for s in changed.values()):
            raise ValueError("Invalid intervention score")
        matched[arm] = summarize(clip, [changed.get(r.get("case")) for r in clip], zero, crossings)

    # A lost depth packet resets the next vote. Check every single scored
    # input symmetrically; don't treat truncation before passage as a miss.
    sensitive = []
    for i, score in enumerate(original):
        if score is None:
            continue
        kept = run_votes(rows[:i], original[:i])[1] + run_votes(rows[i+1:], original[i+1:])[1]
        if not any(kept):
            sensitive.append(i)

    return {
        "reference_rgb_ts": zero,
        "crossing_s": [min(crossings), max(crossings)],
        "crossing_fits": len(crossings),
        "original_floor": main,
        "recent_floor_sensitivity": summarize(rows, dense, zero, crossings),
        "selected_only": matched,
        "deleting_one_scored_tick_no_confirmation_before_clip_end": sensitive,
        "timeline": [
            {**timing(row, zero), "depth_ts": row["depth_ts"], "rgb_ts": row.get("rgb_ts"),
             "score": score, "floor_age_s": row.get("floor_age_s"), "case": row.get("case"),
             "excluded": row.get("reason")}
            for row, score in zip(rows, dense)
        ],
    }


def main():
    digests = {}

    def read(path):
        buf = path.read_bytes()
        digests[path.as_posix()] = hashlib.sha256(buf).hexdigest()
        return json.loads(buf)

    capture = read(REPLAY)
    attr = read(TUBE / "d8/attribution.json")
    walk = read(TUBE / "walk/result.json")
    geometry = read(TUBE / "geometry/lower-rim.json")
    if capture["threshold"] != THRESHOLD or attr["threshold"] != THRESHOLD:
        raise ValueError("D8 threshold changed")
    if capture["model_sha256"] != attr["model_sha256"]:
        raise ValueError("Different D8 models")
    results = {}
    for seq in ("research-center-seq3", "research-center-seq4"):
        cases = [r for r in attr["results"] if r["seq"] == seq]
        results[seq] = passage(seq, capture["sequences"][seq], cases, walk[seq], geometry[seq + "-extended"])
    print(json.dumps({"threshold": THRESHOLD, "model_sha256": capture["model_sha256"],
                      "source_sha256": digests, "sequences": results}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
