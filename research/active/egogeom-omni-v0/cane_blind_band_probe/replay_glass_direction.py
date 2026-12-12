"""Local EXPLORE comparison. Read only the named, previously used ARKit and SANPO inputs."""

from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import psutil

HERE = Path(__file__).resolve().parent
ROUTE = HERE.parent
LOCAL = ROUTE.parents[2] / "artifacts.local"
ART = LOCAL / "work/egogeom-omni-v0"
PROBE = ART / "cane_blind_band_probe"
# Inclusive, zero-based frame numbers. Visual cases, not collision truth.
INDOOR = (
    ("front_blinds", "42444966", 82, 91),
    ("front_balcony", "47333934", 27, 35),
    ("front_wood", "45663099", 93, 96),
    ("side_right", "42446137", 23, 40),
    ("side_left", "47115525", 18, 27),
)
STREET = (
    ("store_corner", "k7SM64BWbyyZThK-T5fr-8lJQcvGQ8Av", 162),
    ("store_side", "N2vCz9-hYT6sPeKYqKXC6LBNNEIiUuDy", 132),
)
MODEL = PROBE / "s24u_v41_g2/pure_rgb/v41_pure_rgb_g2.onnx"


def memory():
    deadline = time.monotonic() + 45
    while True:
        free = psutil.virtual_memory().available / 2**20
        if free >= 2048:
            return {
                "available_mib": round(free),
                "rss_mib": round(psutil.Process().memory_info().rss / 2**20),
            }
        if time.monotonic() > deadline:
            raise MemoryError(f"Only {free:.0f} MiB free")
        time.sleep(0.75)


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def tier(before, p50, p70):
    """GlassCorridorRiskEvaluator without ToF: two caution hits; only current frame needs high."""
    if not before or p50 < 0.1:
        return "NONE"
    return "HIGH" if p70 >= 0.1 else "CAUTION"


def inputs(hashes):
    for label, scene, start, end in INDOOR:
        path = ART / f"zeroshot_eval/arkit_val30_shard00/arkit_{scene}.npz"
        hashes[path.relative_to(LOCAL).as_posix()] = digest(path)
        with np.load(path, allow_pickle=False) as data:
            rgb, offsets, rotations = (
                data["rgb_blob"],
                data["rgb_offsets"],
                data["poses_R"],
            )
            for frame in range(start, end + 1):
                blob = rgb[offsets[frame] : offsets[frame + 1]].tobytes()
                x, _, K = decode(blob, data["orig_hw"], data["K_orig"])
                yield label, frame, x, K, rotations[frame].astype(np.float32)
    # SANPO is sparse (one image every six frames), so inspect only a static image box.
    for label, scene, start in STREET:
        root = LOCAL / "datasets/sanpo-real-coverage-20260927" / scene
        meta = json.loads((root / "description.json").read_bytes())
        camera = meta["session_camera_details"][
            meta["session_camera_location"].index("camera_chest")
        ]
        p = camera["left_camera_params"]
        K0 = np.array([p[k] for k in ("fx", "fy", "cx", "cy")], dtype=np.float32)
        for frame in range(start, start + 25, 6):
            path = root / f"camera_chest/left/video_frames/{frame:06d}.png"
            hashes[path.relative_to(LOCAL).as_posix()] = digest(path)
            x, _, K = decode(
                path.read_bytes(), (p["image_height"], p["image_width"]), K0
            )
            yield label, frame, x, K, None


def summarize(rows):
    """Count states, not separate spoken alerts. Sparse street rows have no two-frame state."""
    groups = {}
    for row in rows:
        key = f"{row['case']}/{row['gate']}/{row['head']}"
        groups.setdefault(key, []).append(row)
    stats = {}
    for name, records in groups.items():
        confirmed = [r["frame"] for r in records if r["tier"] in ("CAUTION", "HIGH")]
        valid = all(r["tier"] != "NOT_EVALUABLE" for r in records)
        stats[name] = {
            "frames": len(records),
            "p50_hits": sum(0 < r["n"] <= 10 * r["p50"] for r in records),
            "p70_hits": sum(0 < r["n"] <= 10 * r["p70"] for r in records),
            "confirmed": len(confirmed) if valid else None,
            "high": sum(r["tier"] == "HIGH" for r in records) if valid else None,
            "first_confirmation": confirmed[0] if confirmed else None,
        }
    return stats


def decode(b, hw, k0):
    im = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)
    h, w = hw
    if im.shape[:2] != (h, w):
        im = cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA)
    ch, cw = min(h, round(w * 3 / 4)), min(w, round(h * 4 / 3))
    y, x = (h - ch) // 2, (w - cw) // 2
    a = cv2.resize(
        im[y : y + ch, x : x + cw],
        (384, 288),
        interpolation=cv2.INTER_AREA if cw > 384 else cv2.INTER_LINEAR,
    )[:, :, ::-1]
    fx, fy, cx, cy = k0
    K = np.array(
        [
            [fx * 384 / cw, 0, (cx - x) * 384 / cw],
            [0, fy * 288 / ch, (cy - y) * 288 / ch],
            [0, 0, 1],
        ],
        dtype="f",
    )
    rgb = (a.astype("f") / 255.0 - np.array([0.485, 0.456, 0.406], "f")) / np.array(
        [0.229, 0.224, 0.225], "f"
    )
    return rgb.transpose(2, 0, 1), a, K


def geom(K, g):
    fx, fy, cx, cy = map(float, (K[0, 0], K[1, 1], K[0, 2], K[1, 2]))
    v, u = np.indices((288, 384), dtype="f")
    ray = np.stack([(u + 0.5 - cx) / fx, (v + 0.5 - cy) / fy, np.ones_like(v)])
    ray /= np.linalg.norm(ray, axis=0)
    g = g / np.linalg.norm(g)
    right = np.cross(g, np.array([0, 0, 1], "f"))
    right /= np.linalg.norm(right)
    level = np.stack([right, g, np.cross(right, g)])
    rays = np.einsum("ij,jhw->ihw", level, ray)
    # Equivalent to computing chord length across the two rays nearest the principal point.
    a = (min(382, max(0, round(cx - 1.0))) + 0.5 - cx) / fx
    b = a + 1 / fx
    y = min(287, max(0, round(cy - 0.5)))
    r = math.hypot(1, (y + 0.5 - cy) / fy)
    chord = 2 * math.sin(0.5 * math.atan2(r / fx, r * r + a * b))
    return rays, np.array([[[[350 * math.sqrt(chord * chord + 1e-12)]]]], dtype="f")


def g31_graph(dest):
    """Swap only the 14 known FP32 initializers in a private copy of this exact G2 export.

    Avoid loading a second model or executing checkpoint pickle on a low-RAM host.
    Checksums pin the export and its two matching PyTorch state_dict layouts. GroupNorm
    weights are folded into broadcast Mul/Add constants by this ONNX exporter.
    """
    import mmap
    import zipfile

    g2 = PROBE / "v41_frozen_glass_head_g2.pt"
    g31 = PROBE / "g31_lowfa_v0/v41_frozen_glass_head_g31_bal_omni.pt"
    expected = {
        MODEL: "047b516e12167bb2268c26e79ab6879864e2818c2eac8895b3a5e6bbcb158b89",
        g2: "14340cf7a8a6a3fc1dfdc134d36ac5429a0c94922153c0cb2eb1c9ff7bd9bca2",
        g31: "a70b1a4c2329634390b96cfc4430851a602fa0071f531c77020ee6ec1966b10a",
    }
    for path, sha in expected.items():
        if digest(path) != sha:
            raise ValueError(f"Wrong export or checkpoint: {path.name}")
    names = (
        "glass_head.lat3.0.weight",
        "onnx::Mul_2066",
        "onnx::Add_2067",
        "glass_head.lat4.0.weight",
        "onnx::Mul_2068",
        "onnx::Add_2069",
        "glass_head.fuse.0.weight",
        "onnx::Mul_2071",
        "onnx::Add_2072",
        "glass_head.fuse.4.weight",
        "onnx::Mul_2073",
        "onnx::Add_2074",
        "glass_head.fuse.7.weight",
        "glass_head.fuse.7.bias",
    )
    output = dest / "v41_g31_bal_omni_fp32.onnx"
    with (
        zipfile.ZipFile(g2) as old,
        zipfile.ZipFile(g31) as new,
        MODEL.open("rb") as src,
        mmap.mmap(src.fileno(), 0, access=mmap.ACCESS_READ) as data,
    ):

        def descriptor(z, path):
            return z.read(path.stem + "/data.pkl").split(b"_metadata", 1)[0]

        if descriptor(old, g2) != descriptor(new, g31):
            raise ValueError("Checkpoint tensor keys, shapes or storage order differ")
        patches = []
        for idx, name in enumerate(names):
            a = old.read(f"{g2.stem}/data/{idx}")
            b = new.read(f"{g31.stem}/data/{idx}")
            at = data.find(a)
            if (
                at < 64
                or name.encode() + b"J" not in data[at - 64 : at]
                or data.find(a, at + 1) >= 0
                or len(a) != len(b)
                or not np.isfinite(np.frombuffer(b, "<f4")).all()
            ):
                raise ValueError(f"Unexpected initializer {name}")
            patches.append((at, name, b))
        with output.open("xb") as dst:
            prev = 0
            for at, _, b in sorted(patches):
                if at < prev:
                    raise ValueError("Overlapping initializers")
                for off in range(prev, at, 2**20):
                    dst.write(data[off : min(at, off + 2**20)])
                dst.write(b)
                prev = at + len(b)
            dst.write(data[prev:])
    (dest / "head.json").write_text(
        json.dumps(
            {
                "source_sha256": {p.name: h for p, h in expected.items()},
                "initializers": [(name, at, len(b)) for at, name, b in patches],
                "output_sha256": digest(output),
            },
            indent=2,
        ),
        encoding="utf8",
    )
    return output


def replay(dest, head):
    dest.mkdir(parents=True)
    memory()
    path = MODEL if head == "G2" else g31_graph(dest)
    start = time.perf_counter()
    cv2.setNumThreads(1)
    print(dest, memory(), flush=True)
    opt = ort.SessionOptions()
    opt.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    opt.enable_cpu_mem_arena = False
    opt.enable_mem_pattern = False
    opt.intra_op_num_threads = 2
    opt.inter_op_num_threads = 1
    opt.add_session_config_entry("session.intra_op.allow_spinning", "0")
    session = ort.InferenceSession(str(path), opt, providers=["CPUExecutionProvider"])
    print(memory(), flush=True)
    hashes = {"model": digest(path)}
    rows = []
    history = {}
    memos = []
    for case, frame, x, K, R in inputs(hashes):
        memory()
        g = np.array([0, 1, 0], "f") if R is None else -R[2]
        rays, hf = geom(K, g)
        nd, prob = session.run(
            ["normal_grav", "glass_prob_s16"],
            {"rgb": x[None], "grav_rays": rays[None], "host_focal": hf},
        )
        prob = prob[0, 0]
        nd = np.abs(nd[0, 1, 8::16, 8::16])
        if (
            nd.shape != (18, 24)
            or prob.shape != (18, 24)
            or not np.isfinite(nd).all()
            or not np.isfinite(prob).all()
        ):
            raise ValueError("invalid geometry or glass output")
        box = np.zeros((18, 24), bool)
        box[4:14, 6:18] = True
        gates = {"box": box}
        if R is not None:
            right, down, fd = rays[:, ::16, ::16]
            gates["cone"] = (
                (fd > 0.25)
                & (np.abs(np.arctan2(right, fd)) <= np.deg2rad(14))
                & (np.abs(np.arcsin(down)) <= np.deg2rad(14))
            )
        for mode, mask in gates.items():
            n = int(mask.sum())
            # An empty forward cone resets the Kotlin detector; keep the frame.
            values = np.where(nd < 0.65, prob, 0)[mask]
            a, b = [int((values >= th).sum()) for th in (0.5, 0.7)]
            status = (
                (
                    tier(history.get((case, mode)) == frame - 1, a / n, b / n)
                    if n
                    else "NONE"
                )
                if R is not None
                else "NOT_EVALUABLE"
            )
            history[(case, mode)] = frame if n and a * 10 >= n else None
            rows.append(
                {
                    "case": case,
                    "frame": frame,
                    "head": head,
                    "gate": mode,
                    "n": n,
                    "p50": a,
                    "p70": b,
                    "tier": status,
                }
            )
        with (dest / "progress.jsonl").open("a") as out:
            out.write(json.dumps(rows[-len(gates) :]) + "\n")
        memos.append(memory())
        if len(memos) == 1:
            print("pilot", memos, flush=True)
    result = {
        "backend": "ORT CPU",
        "version": ort.__version__,
        "numpy": np.__version__,
        "cv2": cv2.__version__,
        "sha256": hashes,
        "seconds": round(time.perf_counter() - start, 2),
        "peak_sampled_rss_mib": max(m["rss_mib"] for m in memos),
        "min_sampled_free_mib": min(m["available_mib"] for m in memos),
        "summary": summarize(rows),
        "rows": rows,
    }
    (dest / "replay.json").write_text(json.dumps(result, indent=2))
    print(dest / "replay.json", result["summary"])


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--head", choices=["G2", "G31"], default="G2")
    args = parser.parse_args()
    folder = PROBE / "glass_route_dev_20261213" / time.strftime("run_%Y%m%d_%H%M%S")
    try:
        replay(folder, args.head)
    except MemoryError as error:
        (folder / "stopped.txt").write_text(str(error), encoding="utf8")
        raise
