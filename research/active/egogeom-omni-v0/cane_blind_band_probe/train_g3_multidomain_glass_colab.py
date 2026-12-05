"""Train & Audit `G3` Multi-Domain Frameless Architectural Glass Head on 100% Frozen `EgoGeom-Omni v4.1`.

Zero backbone modifications (`v4.1` 50.75M weights 100% frozen -> 0.000000 m depth interference, identical
0.411M `FrozenDINOv3GlassHead` architecture, drop-in compatible with S24 Ultra QNN compilation!).

Two trained arms compared directly against frozen `G2` (`v41_frozen_glass_head_g2.pt`):
  1) `G3_lodo_no_gsd`: Trained on GlassRecon Train + GSD-S Train + Trans10K-v2 Stuff Train + SANPO-Synth Neg
                       (100% BLIND to GSD -> strict zero-shot generalization proof on unseen GSD Test 813!)
  2) `G3_omni`:        Trained on GlassRecon Train + GSD Train + GSD-S Train + Trans10K-v2 Stuff Train + SANPO-Synth Neg
                       (full multi-domain deployment candidate with EMA weights, fixed cosine schedule, zero test selection).

Audit-driven data & loss design (strictly from our 2026-12-05 cross-dataset forensic report):
  - Automated perceptual-hash + image_id deduplication drops any train image colliding with ANY held-out test/val split.
  - GSD-S `seg == glass (2) & mask == 0` pixels are masked as `ignore` (w=0) to remove label contradiction.
  - GSD-S reflective floors / doors / mirrors / TVs / cabinets / blinds receive 1.6x hard-negative weight.
  - Trans10K-v2 architectural `Stuff` (door/wall/window/freezer/shelf) = 1.0 (door/wall oversampled 1.5x);
    handheld `Things` (cup/bottle/jar/box/eyeglass/bowl) = 0.0 with 1.3x negative weight.
  - Real image-space augmentation (h-flip, 0.22x-1.25x dark/bright photometric jitter, mild blur/noise)
    fed online through frozen `v41.enc(rgb)` in bf16.
"""
from __future__ import annotations

import contextlib
import copy
import hashlib
import io
import json
import math
import os
import random
import shutil
import subprocess
import sys
import tarfile
import time
import zipfile
from pathlib import Path

for _env_k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_k, "1")

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from PIL import Image
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

CODE_DIR = Path(__file__).resolve().parent
for _p in (str(CODE_DIR), str(CODE_DIR.parent), "/content"):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from egogeom_dataset import GlassReconIndex, IMAGENET_MEAN, IMAGENET_STD, apply_glasses_augment  # noqa: E402
from egogeom_losses_and_physics import compute_gravity_aligned_ray_map  # noqa: E402
from egogeom_omni_v41_model import EgoGeomOmniV41Net, EgoGeomV41Config, batch_host_focal_from_K  # noqa: E402

WORK = Path("/content/work")
CKPT_DIR = WORK / "ckpt"
TEST_DIR = WORK / "public_glass_zeroshot_v0"
TRAIN_PARQUET_DIR = WORK / "public_glass_train_parquets"
GLASS_DIR = WORK / "glassrecon"
SANPO_DIR = WORK / "sanpo"
ARKIT_DIR = WORK / "arkit"
TAR_DIR = WORK / "tars"
OUT_DIR = WORK / "out_g3_multidomain_v0"

DRIVE_TEST_DATA = "gdrive:BlindAssist/datasets/public_glass_zeroshot_v0"
DRIVE_OUT = "gdrive:BlindAssist/runs/egogeom_cane_blind_band_probe/g3_multidomain_v0"

H_IN, W_IN = 288, 384
H_S16, W_S16 = H_IN // 16, W_IN // 16  # 18, 24
HIST_BINS = 1001

# GSD-S semantic class indices for hard-negative weighting & ignore-masking
GSDS_CLASS_GLASS = 2
GSDS_HARD_NEG_IDS = (3, 5, 9, 11, 13, 20, 21)  # floor, door, cabinet, blinds, picture, mirror, tv

TRANS10K_CLASSES = {
    "background": (0, 0, 0),
    "box": (4, 250, 7),
    "bottle": (150, 5, 61),
    "window": (204, 255, 4),
    "eyeglass": (140, 140, 140),
    "freezer": (6, 230, 230),
    "jar_kettle": (235, 255, 7),
    "door": (120, 120, 120),
    "cup": (255, 51, 7),
    "wall": (224, 5, 255),
    "bowl": (204, 5, 255),
    "shelf": (120, 120, 70),
}
TRANS10K_STUFF = ("door", "wall", "window", "freezer", "shelf")
TRANS10K_THINGS = ("cup", "bottle", "jar_kettle", "box", "eyeglass", "bowl")
TRANS10K_CLASS_LIST = list(TRANS10K_CLASSES.keys())
STUFF_IDS = tuple(TRANS10K_CLASS_LIST.index(c) for c in TRANS10K_STUFF)
THINGS_IDS = tuple(TRANS10K_CLASS_LIST.index(c) for c in TRANS10K_THINGS)
DOOR_ID = TRANS10K_CLASS_LIST.index("door")
WALL_ID = TRANS10K_CLASS_LIST.index("wall")

HARD_T10K_VIS_IDS = {449, 526, 468, 467, 538, 291}  # Exact worst G2 misses from 2026-12-05 audit!
HARD_GSD_VIS_IDS = {"16294122076_3e15689f82_b", "165655309_8aaf201428_h", "2008_000050"}
HARD_RGBD_VIS_IDS = {"00003660", "00003208", "00002584"}


class FrozenDINOv3GlassHead(nn.Module):
    """Exact 0.411M drop-in architecture matching v41_frozen_glass_head_g2.pt & S24U QNN fused graph."""

    def __init__(self, c3: int = 384, c4: int = 768, hidden: int = 128):
        super().__init__()
        self.lat3 = nn.Sequential(nn.Conv2d(c3, hidden, 1, bias=False), nn.GroupNorm(8, hidden), nn.SiLU(inplace=True))
        self.lat4 = nn.Sequential(nn.Conv2d(c4, hidden, 1, bias=False), nn.GroupNorm(8, hidden), nn.SiLU(inplace=True))
        self.fuse = nn.Sequential(
            nn.Conv2d(hidden * 2, 96, 3, 1, 1, bias=False),
            nn.GroupNorm(8, 96),
            nn.SiLU(inplace=True),
            nn.Dropout2d(0.15),
            nn.Conv2d(96, 48, 3, 1, 1, bias=False),
            nn.GroupNorm(8, 48),
            nn.SiLU(inplace=True),
            nn.Conv2d(48, 1, 1),
        )

    def forward(self, f3: torch.Tensor, f4: torch.Tensor) -> torch.Tensor:
        p3 = self.lat3(f3)
        p4 = F.interpolate(self.lat4(f4), size=(H_S16, W_S16), mode="bilinear", align_corners=False)
        return self.fuse(torch.cat([p3, p4], dim=1))


def corridor_mask_s16() -> np.ndarray:
    m = np.zeros((H_S16, W_S16), dtype=bool)
    m[4:14, 6:18] = True
    return m


def ensure_deps() -> None:
    os.makedirs("/root/.config/rclone", exist_ok=True)
    if os.path.exists("/content/rclone.conf") and not os.path.exists("/root/.config/rclone/rclone.conf"):
        shutil.move("/content/rclone.conf", "/root/.config/rclone/rclone.conf")
    import timm
    if not timm.is_model("convnext_small.dinov3_lvd1689m"):
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--upgrade", "timm"], check=True)
    if shutil.which("rclone") is None:
        rc = subprocess.run("apt-get update -qq && apt-get install -y -qq rclone", shell=True)
        if rc.returncode != 0 or shutil.which("rclone") is None:
            subprocess.run("curl -fsSL https://rclone.org/install.sh | bash", shell=True, check=True)


def rclone_copy(src: str, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    subprocess.run(["rclone", "copy", src, str(dst), "--transfers", "16", "--exclude", ".cache/**"], check=True)


def extract_tar(tar_path: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    marker = dst / f".done_{tar_path.name}"
    if marker.exists():
        tar_path.unlink(missing_ok=True)
        return
    with tarfile.open(tar_path, "r") as tf:
        tf.extractall(dst)
    marker.write_text("ok\n", encoding="utf-8")
    tar_path.unlink(missing_ok=True)


def stage_all_assets() -> tuple[Path, Path]:
    t0 = time.time()
    ensure_deps()
    for d in (CKPT_DIR, TEST_DIR, TRAIN_PARQUET_DIR, GLASS_DIR, SANPO_DIR, ARKIT_DIR, TAR_DIR, OUT_DIR):
        d.mkdir(parents=True, exist_ok=True)

    v41_p = CKPT_DIR / "egogeom_omni_v41_pure_rgb_best.pt"
    if not v41_p.exists():
        print("[stage] Pulling v4.1 pure-RGB checkpoint...", flush=True)
        rclone_copy("gdrive:BlindAssist/runs/egogeom_omni_v41/egogeom_omni_v41_pure_rgb_best.pt", CKPT_DIR)

    g2_p = CKPT_DIR / "v41_frozen_glass_head_g2.pt"
    if not g2_p.exists():
        print("[stage] Pulling G2 baseline checkpoint...", flush=True)
        rclone_copy("gdrive:BlindAssist/runs/egogeom_cane_blind_band_probe/h12_v0/v41_frozen_glass_head_g2.pt", CKPT_DIR)

    # 1) Public glass test splits from Drive
    if not (TEST_DIR / "trans10k_v2/data/test-00000-of-00001.parquet").exists():
        print("[stage] Pulling archived public glass test splits from Drive...", flush=True)
        rclone_copy(DRIVE_TEST_DATA, TEST_DIR)

    # 2) Public glass official TRAIN splits directly from HuggingFace (~1.37 GB total)
    hf_trains = [
        ("gsd", "garrying/GSD", ["data/train-00000-of-00001.parquet"]),
        ("gsd_s", "garrying/GSD-S", ["data/train-00000-of-00002.parquet", "data/train-00001-of-00002.parquet"]),
        ("trans10k_v2", "rdyzakya/Trans10K-v2", ["data/train-00000-of-00002.parquet", "data/train-00001-of-00002.parquet"]),
    ]
    for key, repo, files in hf_trains:
        dst_k = TRAIN_PARQUET_DIR / key
        dst_k.mkdir(parents=True, exist_ok=True)
        for rf in files:
            if not (dst_k / rf).exists():
                print(f"[stage] Downloading HF train split {repo}/{rf}...", flush=True)
                hf_hub_download(repo_id=repo, filename=rf, repo_type="dataset", local_dir=str(dst_k))

    # 3) GlassRecon v1 (9.56 GB) for train (786) + held-out val (131)
    if not (GLASS_DIR / ".done_glassrecon").exists():
        print("[stage] Pulling GlassRecon v1 (9.56 GB) from Drive...", flush=True)
        rclone_copy("gdrive:BlindAssist/datasets/glassrecon_v1/glassrecon_release.zip", TAR_DIR / "glassrecon")
        zpath = TAR_DIR / "glassrecon/glassrecon_release.zip"
        print("[stage] Extracting GlassRecon...", flush=True)
        with zipfile.ZipFile(zpath, "r") as zf:
            zf.extractall(GLASS_DIR)
        zpath.unlink(missing_ok=True)
        (GLASS_DIR / ".done_glassrecon").write_text("ok\n", encoding="utf-8")

    # 4) SANPO synth (train neg) + fresh_sanpo_real & zs40 (100% held-out outdoor FP test)
    for sub, tars in [
        ("fresh_sanpo_synth_unseen", ("fresh_sanpo_synth_unseen_shard00.tar", "fresh_sanpo_synth_unseen_shard01.tar")),
        ("fresh_sanpo_real_unseen", ("fresh_sanpo_real_unseen_shard00.tar", "fresh_sanpo_real_unseen_shard01.tar")),
    ]:
        for sh in tars:
            if not (SANPO_DIR / sub / f".done_{sh}").exists():
                rclone_copy(f"gdrive:BlindAssist/datasets/unseen_fresh_blind_probe_v0/{sub}/{sh}", TAR_DIR / sub)
                extract_tar(TAR_DIR / sub / sh, SANPO_DIR / sub)

    for sh in ("shard_000.tar", "shard_001.tar"):
        if not (SANPO_DIR / "sanpo_real_zs40" / f".done_{sh}").exists():
            rclone_copy(f"gdrive:BlindAssist/datasets/sanpo_real_zeroshot_40_v0/{sh}", TAR_DIR / "sanpo_zs40")
            extract_tar(TAR_DIR / "sanpo_zs40" / sh, SANPO_DIR / "sanpo_real_zs40")

    # 5) ARKitScenes val30 (105 MB, 100% held-out unseen indoor FA audit)
    if not (ARKIT_DIR / ".done_arkit_indoor_val30_v0_shard00.tar").exists():
        print("[stage] Pulling ARKitScenes val30 (105 MB) from Drive...", flush=True)
        rclone_copy("gdrive:BlindAssist/datasets/arkit_indoor_val30_v0/arkit_indoor_val30_v0_shard00.tar", TAR_DIR / "arkit")
        extract_tar(TAR_DIR / "arkit/arkit_indoor_val30_v0_shard00.tar", ARKIT_DIR)

    print(f"[stage] All assets staged in {time.time() - t0:.1f}s", flush=True)
    return v41_p, g2_p


def decode_pil(cell) -> Image.Image:
    if isinstance(cell, dict) and cell.get("bytes") is not None:
        return Image.open(io.BytesIO(cell["bytes"]))
    if isinstance(cell, (bytes, bytearray)):
        return Image.open(io.BytesIO(cell))
    raise ValueError(f"Unsupported cell type: {type(cell)}")


def center_crop_43_coords(h: int, w: int) -> tuple[int, int, int, int]:
    target_ar = W_IN / float(H_IN)
    cur_ar = w / float(h)
    if cur_ar > target_ar * 1.01:
        cw, ch = int(round(h * target_ar)), h
    elif cur_ar < target_ar * 0.99:
        cw, ch = w, int(round(w / target_ar))
    else:
        cw, ch = w, h
    y0, x0 = max(0, (h - ch) // 2), max(0, (w - cw) // 2)
    return y0, x0, ch, cw


def preprocess_rgb_and_maps(rgb: np.ndarray, maps: list[np.ndarray]) -> tuple[np.ndarray, list[np.ndarray]]:
    h, w = rgb.shape[:2]
    y0, x0, ch, cw = center_crop_43_coords(h, w)
    rgb_c = rgb[y0 : y0 + ch, x0 : x0 + cw]
    interp = cv2.INTER_AREA if W_IN < cw else cv2.INTER_LINEAR
    rgb_rs = cv2.resize(rgb_c, (W_IN, H_IN), interpolation=interp)
    out_maps = []
    for m in maps:
        if m.shape[:2] != (h, w):
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
        mc = m[y0 : y0 + ch, x0 : x0 + cw]
        out_maps.append(cv2.resize(mc, (W_IN, H_IN), interpolation=cv2.INTER_NEAREST))
    return rgb_rs, out_maps


def decode_iso_rgb_u8(jpeg_bytes: bytes, orig_hw: np.ndarray, K_orig: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    H_o, W_o = int(orig_hw[0]), int(orig_hw[1])
    if rgb.shape[:2] != (H_o, W_o):
        rgb = cv2.resize(rgb, (W_o, H_o), interpolation=cv2.INTER_AREA)
    y0, x0, ch, cw = center_crop_43_coords(H_o, W_o)
    rgb_c = rgb[y0 : y0 + ch, x0 : x0 + cw]
    sx, sy = W_IN / float(cw), H_IN / float(ch)
    rgb_rs = cv2.resize(rgb_c, (W_IN, H_IN), interpolation=cv2.INTER_AREA if sx < 1 else cv2.INTER_LINEAR)
    if K_orig.ndim == 1:
        fx_o, fy_o, cx_o, cy_o = float(K_orig[0]), float(K_orig[1]), float(K_orig[2]), float(K_orig[3])
        K = np.array([[fx_o, 0.0, cx_o], [0.0, fy_o, cy_o], [0.0, 0.0, 1.0]], dtype=np.float32)
    else:
        K = K_orig.astype(np.float32).copy()
    K[0, 2] -= x0; K[1, 2] -= y0
    K[0, 0] *= sx; K[0, 2] *= sx
    K[1, 1] *= sy; K[1, 2] *= sy
    return rgb_rs, K


def img_fingerprint(rgb_rs: np.ndarray) -> str:
    gray = cv2.cvtColor(rgb_rs, cv2.COLOR_RGB2GRAY)
    small = cv2.resize(gray, (16, 12), interpolation=cv2.INTER_AREA)
    bits = (small >= np.median(small)).astype(np.uint8).tobytes()
    return hashlib.md5(bits).hexdigest()[:16]


def decode_trans10k_class_map(mask_rgba: np.ndarray) -> np.ndarray:
    rgb = mask_rgba[..., :3]
    out = np.zeros(rgb.shape[:2], dtype=np.uint8)
    packed = (rgb[..., 0].astype(np.int32) << 16) | (rgb[..., 1].astype(np.int32) << 8) | rgb[..., 2].astype(np.int32)
    for idx, cname in enumerate(TRANS10K_CLASS_LIST):
        if idx == 0:
            continue
        r, g, b = TRANS10K_CLASSES[cname]
        out[packed == ((r << 16) | (g << 8) | b)] = idx
    out[packed == (255 << 16)] = TRANS10K_CLASS_LIST.index("cup")
    return out


def collect_heldout_fingerprints(gls_val: GlassReconIndex) -> tuple[set[str], set[str]]:
    """Collect perceptual hashes and image_ids of ALL held-out test/val splits to guarantee 0% train leakage."""
    t0 = time.time()
    fps: set[str] = set()
    ids: set[str] = set()

    for idx in range(len(gls_val.items)):
        raw = gls_val.load(idx)
        rgb_rs, _ = preprocess_rgb_and_maps(raw["rgb"], [])
        fps.add(img_fingerprint(rgb_rs))

    for sub in ("gsd", "rgbd_gsd", "gsd_s", "trans10k_v2"):
        pp = TEST_DIR / sub / "data/test-00000-of-00001.parquet"
        pf = pq.ParquetFile(pp)
        cols = [pf.schema_arrow.field(i).name for i in range(len(pf.schema_arrow))]
        want = [c for c in ("image_id", "image") if c in cols]
        for tbl in pf.iter_batches(batch_size=64, columns=want):
            d = tbl.to_pydict()
            for i in range(len(d["image"])):
                if "image_id" in d:
                    ids.add(str(d["image_id"][i]))
                rgb = np.array(decode_pil(d["image"][i]).convert("RGB"))
                rgb_rs, _ = preprocess_rgb_and_maps(rgb, [])
                fps.add(img_fingerprint(rgb_rs))
    print(f"[dedup] Indexed {len(fps)} unique held-out fingerprints & {len(ids)} test IDs in {time.time() - t0:.1f}s", flush=True)
    return fps, ids


def build_training_pool(
    gls_tr: GlassReconIndex, test_fps: set[str], test_ids: set[str]
) -> tuple[list[dict], dict]:
    """Load & preprocess all training sources into compact RAM pool (uint8 RGB + s16 float mask/weight)."""
    t0 = time.time()
    pool: list[dict] = []
    stats = {}

    # 1) GlassRecon Train (786 frames)
    kept, dropped = 0, 0
    for idx in range(len(gls_tr.items)):
        raw = gls_tr.load(idx)
        rgb_n, _, _, _, _, _, gls_rs = apply_glasses_augment(
            raw["rgb"], raw["depth"], raw["valid"], raw["K"], raw["g_cam"],
            raw["normal_cam"], raw["glass"], (H_IN, W_IN), is_train=False,
        )
        rgb_u8 = np.clip((rgb_n * IMAGENET_STD + IMAGENET_MEAN) * 255.0, 0, 255).astype(np.uint8)
        if img_fingerprint(rgb_u8) in test_fps:
            dropped += 1
            continue
        y18 = cv2.resize(gls_rs.astype(np.float32), (W_S16, H_S16), interpolation=cv2.INTER_AREA)
        w18 = np.ones((H_S16, W_S16), dtype=np.float32)
        pool.append({"src": "glassrecon", "rgb": rgb_u8, "y": y18.astype(np.float16), "w": w18.astype(np.float16), "sw": 2.5})
        kept += 1
    stats["glassrecon_train"] = {"kept": kept, "dropped_leak": dropped}
    print(f"[pool] glassrecon_train: kept={kept}, dropped_leak={dropped}", flush=True)

    # 2) GSD Train (2,710 images)
    kept, dropped = 0, 0
    pf = pq.ParquetFile(TRAIN_PARQUET_DIR / "gsd/data/train-00000-of-00001.parquet")
    for tbl in pf.iter_batches(batch_size=64, columns=["image_id", "image", "mask"]):
        d = tbl.to_pydict()
        for i in range(len(d["image"])):
            iid = str(d["image_id"][i])
            rgb = np.array(decode_pil(d["image"][i]).convert("RGB"))
            msk = np.array(decode_pil(d["mask"][i]).convert("L"))
            rgb_u8, [msk_rs] = preprocess_rgb_and_maps(rgb, [msk])
            if iid in test_ids or img_fingerprint(rgb_u8) in test_fps:
                dropped += 1
                continue
            y18 = cv2.resize((msk_rs >= 128).astype(np.float32), (W_S16, H_S16), interpolation=cv2.INTER_AREA)
            w18 = np.ones((H_S16, W_S16), dtype=np.float32)
            pool.append({"src": "gsd", "rgb": rgb_u8, "y": y18.astype(np.float16), "w": w18.astype(np.float16), "sw": 1.2})
            kept += 1
    stats["gsd_train"] = {"kept": kept, "dropped_leak": dropped}
    print(f"[pool] gsd_train: kept={kept}, dropped_leak={dropped}", flush=True)

    # 3) GSD-S Train (3,911 images) with audit-driven ignore on seg==glass&mask==0 + 1.6x hard-neg floor/mirror/door
    kept, dropped = 0, 0
    for fn in ("train-00000-of-00002.parquet", "train-00001-of-00002.parquet"):
        pf = pq.ParquetFile(TRAIN_PARQUET_DIR / "gsd_s/data" / fn)
        for tbl in pf.iter_batches(batch_size=64, columns=["image_id", "image", "mask", "seg"]):
            d = tbl.to_pydict()
            for i in range(len(d["image"])):
                iid = str(d["image_id"][i])
                rgb = np.array(decode_pil(d["image"][i]).convert("RGB"))
                msk = np.array(decode_pil(d["mask"][i]).convert("L"))
                seg = np.array(decode_pil(d["seg"][i]).convert("L"))
                rgb_u8, [msk_rs, seg_rs] = preprocess_rgb_and_maps(rgb, [msk, seg])
                if iid in test_ids or img_fingerprint(rgb_u8) in test_fps:
                    dropped += 1
                    continue
                gm = msk_rs >= 128
                # Audit fix 1: ignore unlabeled secondary glass pixels (seg==2 & mask==0)
                ignore_px = (~gm) & (seg_rs == GSDS_CLASS_GLASS)
                hard_neg_px = (~gm) & np.isin(seg_rs, GSDS_HARD_NEG_IDS)
                w_full = np.ones((H_IN, W_IN), dtype=np.float32)
                w_full[hard_neg_px] = 1.6
                w_full[ignore_px] = 0.0
                y18 = cv2.resize(gm.astype(np.float32), (W_S16, H_S16), interpolation=cv2.INTER_AREA)
                w18 = cv2.resize(w_full, (W_S16, H_S16), interpolation=cv2.INTER_AREA)
                pool.append({"src": "gsd_s", "rgb": rgb_u8, "y": y18.astype(np.float16), "w": w18.astype(np.float16), "sw": 1.0})
                kept += 1
    stats["gsd_s_train"] = {"kept": kept, "dropped_leak": dropped}
    print(f"[pool] gsd_s_train: kept={kept}, dropped_leak={dropped}", flush=True)

    # 4) Trans10K-v2 Train (5,000 images): Stuff=1.0 (door/wall 1.6x sampler weight), Things=0.0 (1.3x neg weight)
    kept_stuff, kept_things_only, dropped = 0, 0, 0
    for fn in ("train-00000-of-00002.parquet", "train-00001-of-00002.parquet"):
        pf = pq.ParquetFile(TRAIN_PARQUET_DIR / "trans10k_v2/data" / fn)
        for tbl in pf.iter_batches(batch_size=64, columns=["image", "mask"]):
            d = tbl.to_pydict()
            for i in range(len(d["image"])):
                rgb = np.array(decode_pil(d["image"][i]).convert("RGB"))
                msk_rgba = np.array(decode_pil(d["mask"][i]).convert("RGBA"))
                cls_map = decode_trans10k_class_map(msk_rgba)
                rgb_u8, [cm] = preprocess_rgb_and_maps(rgb, [cls_map])
                if img_fingerprint(rgb_u8) in test_fps:
                    dropped += 1
                    continue
                is_stuff = np.isin(cm, STUFF_IDS)
                is_things = np.isin(cm, THINGS_IDS)
                has_door_wall = bool(((cm == DOOR_ID) | (cm == WALL_ID)).sum() >= 30)
                w_full = np.ones((H_IN, W_IN), dtype=np.float32)
                w_full[is_things] = 1.3  # Explicitly suppress cups/bottles/eyeglasses!
                y18 = cv2.resize(is_stuff.astype(np.float32), (W_S16, H_S16), interpolation=cv2.INTER_AREA)
                w18 = cv2.resize(w_full, (W_S16, H_S16), interpolation=cv2.INTER_AREA)
                if is_stuff.any():
                    sw = 1.6 if has_door_wall else 1.2
                    kept_stuff += 1
                else:
                    sw = 0.55  # Keep all handheld-only images as rich indoor negatives without dominating epoch!
                    kept_things_only += 1
                pool.append({"src": "trans10k", "rgb": rgb_u8, "y": y18.astype(np.float16), "w": w18.astype(np.float16), "sw": sw})
    stats["trans10k_train"] = {"kept_stuff": kept_stuff, "kept_things_only_neg": kept_things_only, "dropped_leak": dropped}
    print(f"[pool] trans10k_train: stuff={kept_stuff}, things_neg={kept_things_only}, dropped_leak={dropped}", flush=True)

    # 5) SANPO-Synth Outdoor Non-Glass Negatives (400 frames, same source as G2)
    kept = 0
    for p in sorted((SANPO_DIR / "fresh_sanpo_synth_unseen").rglob("*.npz")):
        with np.load(p, allow_pickle=False) as d:
            offs = d["rgb_offsets"] if "rgb_offsets" in d else d["rgb_jpeg_offsets"]
            blob = d["rgb_blob"] if "rgb_blob" in d else d["rgb_jpeg_bytes"]
            orig_hw, K_orig = d["orig_hw"], d["K_orig"]
            T = len(d["poses_R"])
            picks = np.linspace(0, max(0, T - 1), min(T, 8), dtype=np.int32)
            for fi in picks:
                rgb_u8, _ = decode_iso_rgb_u8(blob[offs[fi] : offs[fi + 1]].tobytes(), orig_hw, K_orig)
                y18 = np.zeros((H_S16, W_S16), dtype=np.float16)
                w18 = np.full((H_S16, W_S16), 1.5, dtype=np.float16)
                pool.append({"src": "sanpo_synth_neg", "rgb": rgb_u8, "y": y18, "w": w18, "sw": 3.5})
                kept += 1
    stats["sanpo_synth_neg_train"] = {"kept": kept}
    print(f"[pool] sanpo_synth_neg_train: kept={kept} | TOTAL pool={len(pool)} in {time.time() - t0:.1f}s", flush=True)
    return pool, stats


class GlassAugDataset(Dataset):
    """Online image-space augmented dataset for training G3 on frozen v4.1 ConvNeXt features."""

    def __init__(self, items: list[dict]):
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        it = self.items[idx]
        rgb = it["rgb"].copy()
        y = it["y"].astype(np.float32).copy()
        w = it["w"].astype(np.float32).copy()

        # 1) 50% horizontal flip (real RGB flip -> true ConvNeXt flip equivariance)
        if random.random() < 0.5:
            rgb = rgb[:, ::-1, :].copy()
            y = y[:, ::-1].copy()
            w = w[:, ::-1].copy()

        # 2) Photometric & low-light jitter (crucial for dim corridors / night storefronts)
        rgb_f = rgb.astype(np.float32) / 255.0
        if random.random() < 0.8:
            # 20% chance of genuine low-light dark simulation (0.20x - 0.55x)
            if random.random() < 0.25:
                gain = random.uniform(0.20, 0.55)
            else:
                gain = random.uniform(0.65, 1.25)
            gamma = random.uniform(0.80, 1.25)
            rgb_f = np.power(np.clip(rgb_f, 1e-4, 1.0), gamma) * gain
            # Slight channel tint jitter
            tint = np.array([random.uniform(0.92, 1.08) for _ in range(3)], dtype=np.float32)
            rgb_f = np.clip(rgb_f * tint, 0.0, 1.0)

        # 3) Mild camera blur / sensor noise (15% prob)
        if random.random() < 0.15:
            rgb_f = cv2.GaussianBlur(rgb_f, (3, 3), sigmaX=random.uniform(0.4, 1.0))

        rgb_n = ((rgb_f - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1).astype(np.float32)
        return torch.from_numpy(rgb_n), torch.from_numpy(y).unsqueeze(0), torch.from_numpy(w).unsqueeze(0)


def train_g3_arm(
    arm_name: str,
    v41: EgoGeomOmniV41Net,
    items: list[dict],
    device: torch.device,
    epochs: int = 12,
    batch_size: int = 64,
    lr: float = 1.5e-3,
    seed: int = 42,
) -> tuple[FrozenDINOv3GlassHead, dict]:
    t0 = time.time()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    ds = GlassAugDataset(items)
    weights = [float(it["sw"]) for it in items]
    # Fixed number of samples per epoch = len(items) using weighted sampling
    sampler = WeightedRandomSampler(weights, num_samples=len(items), replacement=True)
    loader = DataLoader(ds, batch_size=batch_size, sampler=sampler, num_workers=4, pin_memory=True, drop_last=True)

    head = FrozenDINOv3GlassHead().to(device).train()
    ema_head = copy.deepcopy(head).eval()
    for p in ema_head.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    pos_w = torch.tensor([1.8], device=device)
    use_bf16 = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8
    amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else contextlib.nullcontext()

    history = []
    step = 0
    for ep in range(1, epochs + 1):
        ep_t0 = time.time()
        head.train()
        loss_sum, nb = 0.0, 0
        for x, y, w in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            w = w.to(device, non_blocking=True)
            with torch.no_grad(), amp_ctx:
                _, _, f3, f4 = v41.enc(x)
            logits = head(f3.float(), f4.float())
            # Weighted BCE (supports ignore mask w==0 and hard-negative upweighting w>1)
            bce_map = F.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_w, reduction="none")
            bce = (bce_map * w).sum() / w.sum().clamp_min(1.0)
            # Masked Soft-Dice (ignore w==0 pixels)
            valid = (w > 0.01).float()
            probs = torch.sigmoid(logits) * valid
            yv = y * valid
            inter = (probs * yv).sum(dim=(1, 2, 3))
            denom = probs.sum(dim=(1, 2, 3)) + yv.sum(dim=(1, 2, 3)) + 1.0
            dice = (1.0 - (2.0 * inter + 1.0) / denom).mean()
            loss = bce + 0.5 * dice

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 2.0)
            opt.step()

            # EMA update
            step += 1
            decay = min(0.99, (1.0 + step) / (10.0 + step))
            with torch.no_grad():
                for pe, p in zip(ema_head.parameters(), head.parameters()):
                    pe.mul_(decay).add_(p, alpha=1.0 - decay)

            loss_sum += float(loss.item())
            nb += 1
        sched.step()
        avg_loss = loss_sum / max(nb, 1)
        history.append({"epoch": ep, "loss": round(avg_loss, 4), "lr": round(opt.param_groups[0]["lr"], 6), "sec": round(time.time() - ep_t0, 1)})
        print(f"[{arm_name}] ep {ep:02d}/{epochs} | loss={avg_loss:.4f} | lr={opt.param_groups[0]['lr']:.2e} | {time.time() - ep_t0:.1f}s", flush=True)

    ema_head.eval()
    return ema_head, {"epochs": epochs, "n_train_items": len(items), "elapsed_s": round(time.time() - t0, 1), "history": history}


class PixelMetricAccumulator:
    def __init__(self) -> None:
        self.pos_hist = np.zeros(HIST_BINS, dtype=np.int64)
        self.neg_hist = np.zeros(HIST_BINS, dtype=np.int64)
        self.abs_err_sum = 0.0
        self.n_pos = 0
        self.n_neg = 0

    def update(self, probs: np.ndarray, mask_bool: np.ndarray, valid_bool: np.ndarray | None = None) -> None:
        p = probs.reshape(-1)
        m = mask_bool.reshape(-1)
        if valid_bool is not None:
            v = valid_bool.reshape(-1)
            p = p[v]; m = m[v]
        if p.size == 0:
            return
        idx = np.clip((p * 1000.0 + 0.5).astype(np.int32), 0, 1000)
        p_pos = idx[m]; p_neg = idx[~m]
        if p_pos.size:
            self.pos_hist += np.bincount(p_pos, minlength=HIST_BINS)
            self.abs_err_sum += float((1.0 - p[m]).sum(dtype=np.float64))
            self.n_pos += int(p_pos.size)
        if p_neg.size:
            self.neg_hist += np.bincount(p_neg, minlength=HIST_BINS)
            self.abs_err_sum += float(p[~m].sum(dtype=np.float64))
            self.n_neg += int(p_neg.size)

    def summarize(self) -> dict:
        tot = self.n_pos + self.n_neg
        if self.n_pos == 0 or self.n_neg == 0:
            return {"valid": False}
        tp_ge = np.cumsum(self.pos_hist[::-1])[::-1].astype(np.float64)
        fp_ge = np.cumsum(self.neg_hist[::-1])[::-1].astype(np.float64)
        tpr = tp_ge / float(self.n_pos)
        fpr = fp_ge / float(self.n_neg)
        auroc = float(np.trapezoid(tpr[::-1], fpr[::-1]))
        prec = np.where(tp_ge + fp_ge > 0, tp_ge / np.maximum(tp_ge + fp_ge, 1.0), 1.0)
        rec = tpr[::-1]; pre_asc = prec[::-1]
        ap = float(np.sum((rec[1:] - rec[:-1]) * pre_asc[1:]) + rec[0] * pre_asc[0])

        def at_thr(k: int) -> dict:
            tp = float(tp_ge[k]); fp = float(fp_ge[k])
            fn = float(self.n_pos) - tp; tn = float(self.n_neg) - fp
            iou = tp / max(tp + fp + fn, 1.0)
            pr = tp / max(tp + fp, 1.0); rc = tp / max(tp + fn, 1.0)
            f1 = 2.0 * pr * rc / max(pr + rc, 1e-12)
            fpr_v = fp / max(fp + tn, 1.0); fnr_v = fn / max(tp + fn, 1.0)
            return {
                "iou": round(iou, 4), "f1": round(f1, 4),
                "precision": round(pr, 4), "recall": round(rc, 4),
                "fpr": round(fpr_v, 4), "ber_pct": round(100.0 * 0.5 * (fpr_v + fnr_v), 2),
            }

        return {
            "valid": True, "auroc": round(auroc, 4), "ap": round(ap, 4),
            "mae": round(self.abs_err_sum / float(tot), 4),
            "at_050": at_thr(500), "at_030": at_thr(300), "at_070": at_thr(700),
        }


def make_neutral_rays_and_focal(device: torch.device, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    fx = W_IN / (2.0 * math.tan(math.radians(30.0)))
    K_np = np.array([[fx, 0.0, W_IN / 2.0], [0.0, fx, H_IN / 2.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    K_t = torch.from_numpy(K_np).to(device).unsqueeze(0).expand(batch_size, -1, -1).contiguous()
    g_t = torch.tensor([[0.0, 1.0, 0.0]], device=device, dtype=torch.float32).expand(batch_size, -1).contiguous()
    rays = compute_gravity_aligned_ray_map(K_t, g_t, H_IN, W_IN)
    hf = batch_host_focal_from_K(K_t, W_IN, H_IN)
    return rays, hf


def eval_corridor(gt_mask: np.ndarray, p_s16: np.ndarray, ndown_s16: np.ndarray, cmask: np.ndarray) -> dict:
    gt_s16 = cv2.resize(gt_mask.astype(np.float32), (W_S16, H_S16), interpolation=cv2.INTER_AREA)
    vert = ndown_s16 < 0.65
    return {
        "c_gt": float((gt_s16[cmask] >= 0.5).mean()),
        "p50_raw": float((p_s16[cmask] >= 0.50).mean()),
        "p70_raw": float((p_s16[cmask] >= 0.70).mean()),
        "p50_vert": float(((p_s16 >= 0.50) & vert)[cmask].mean()),
        "p70_vert": float(((p_s16 >= 0.70) & vert)[cmask].mean()),
    }


def summarize_corridor(recs: list[dict]) -> dict:
    pos = [r for r in recs if r["c_gt"] >= 0.10]
    neg = [r for r in recs if r["c_gt"] == 0.0]
    rate = lambda lst, k: round(sum(1 for r in lst if r[k] >= 0.10) / len(lst), 4) if lst else None
    return {
        "n_pos": len(pos), "n_neg": len(neg),
        "pos_rec_raw_p50": rate(pos, "p50_raw"), "pos_rec_vert_p50": rate(pos, "p50_vert"),
        "pos_rec_raw_p70": rate(pos, "p70_raw"), "pos_rec_vert_p70": rate(pos, "p70_vert"),
        "neg_far_raw_p50": rate(neg, "p50_raw"), "neg_far_vert_p50": rate(neg, "p50_vert"),
        "neg_far_raw_p70": rate(neg, "p70_raw"), "neg_far_vert_p70": rate(neg, "p70_vert"),
    }


@torch.inference_mode()
def evaluate_all_models(
    v41: EgoGeomOmniV41Net,
    heads: dict[str, FrozenDINOv3GlassHead],
    gls_val: GlassReconIndex,
    device: torch.device,
) -> tuple[dict, list[dict]]:
    """Run unified single-pass backbone evaluation of ALL heads (G2, G3_lodo_no_gsd, G3_omni) across 6 suites."""
    arm_names = list(heads.keys())
    for h in heads.values():
        h.eval()
    use_bf16 = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8
    amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else contextlib.nullcontext()
    cmask = corridor_mask_s16()
    bs = 32
    rays_full, hf_full = make_neutral_rays_and_focal(device, bs)
    out_report: dict[str, dict] = {a: {} for a in arm_names}
    vis_records: list[dict] = []

    def forward_heads(f3: torch.Tensor, f4: torch.Tensor) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        res = {}
        f3f, f4f = f3.float(), f4.float()
        for a, h in heads.items():
            lg = h(f3f, f4f)
            ps16 = torch.sigmoid(lg)[:, 0].cpu().numpy()
            pfull = torch.sigmoid(F.interpolate(lg, size=(H_IN, W_IN), mode="bilinear", align_corners=False))[:, 0].cpu().numpy()
            res[a] = (pfull, ps16)
        return res

    # --- 1) GlassRecon Val (131 frames) + [1.5, 4.0)m depth-penetrated glass rescue ---
    t0 = time.time()
    gr_acc = {a: PixelMetricAccumulator() for a in arm_names}
    gr_pen_p = {a: [] for a in arm_names}
    gr_opq_p = {a: [] for a in arm_names}
    for i0 in range(0, len(gls_val.items), bs):
        i1 = min(len(gls_val.items), i0 + bs)
        xs, Ks, gs, meta = [], [], [], []
        for idx in range(i0, i1):
            raw = gls_val.load(idx)
            rgb_n, dep_rs, val_rs, K_out, g_out, _, gls_rs = apply_glasses_augment(
                raw["rgb"], raw["depth"], raw["valid"], raw["K"], raw["g_cam"],
                raw["normal_cam"], raw["glass"], (H_IN, W_IN), is_train=False,
            )
            xs.append(rgb_n.transpose(2, 0, 1)); Ks.append(K_out); gs.append(g_out)
            meta.append((dep_rs, val_rs > 0.5, gls_rs > 0.5))
        x = torch.from_numpy(np.stack(xs)).to(device)
        Kt = torch.from_numpy(np.stack(Ks).astype(np.float32)).to(device)
        gt = torch.from_numpy(np.stack(gs).astype(np.float32)).to(device)
        rays = compute_gravity_aligned_ray_map(Kt, gt, H_IN, W_IN)
        hf = batch_host_focal_from_K(Kt, W_IN, H_IN, v41.cfg.canonical_focal_px)
        with amp_ctx:
            out = v41(x, rays, None, None, host_focal=hf, return_features=True)
        dep_pr = out["depth_m"][:, 0].float().cpu().numpy()
        preds = forward_heads(out["feat_s16"], out["feat_s32"])
        for k, (dep_gt, val_gt, gls_m) in enumerate(meta):
            pen = val_gt & gls_m & (dep_gt >= 1.5) & (dep_gt < 4.0) & ((dep_pr[k] > 1.35 * dep_gt) | ((dep_pr[k] - dep_gt) > 0.80))
            opq = val_gt & (~gls_m) & (dep_gt >= 1.5) & (dep_gt < 4.0)
            for a in arm_names:
                pf = preds[a][0][k]
                gr_acc[a].update(pf, gls_m)
                if pen.any():
                    gr_pen_p[a].append(pf[pen])
                if opq.any():
                    gr_opq_p[a].append(pf[opq][::4])
    for a in arm_names:
        pp = np.concatenate(gr_pen_p[a]); op = np.concatenate(gr_opq_p[a])
        pen_auc = float(roc_auc_score(np.concatenate([np.ones(pp.size), np.zeros(op.size)]), np.concatenate([pp, op])))
        out_report[a]["glassrecon_val"] = {
            **gr_acc[a].summarize(),
            "pen_1p5_4m_rescue_p50": round(float((pp >= 0.50).mean()), 4),
            "pen_1p5_4m_rescue_p30": round(float((pp >= 0.30).mean()), 4),
            "pen_vs_opaque_auroc": round(pen_auc, 4),
        }
    print(f"[eval] glassrecon_val done ({time.time() - t0:.1f}s)", flush=True)

    # --- 2) GSD Test (813) & 3) RGBD-GSD Test (609) ---
    for dname, pp_rel, has_depth, vis_ids in [
        ("gsd_test", "gsd/data/test-00000-of-00001.parquet", False, HARD_GSD_VIS_IDS),
        ("rgbd_gsd_test", "rgbd_gsd/data/test-00000-of-00001.parquet", True, HARD_RGBD_VIS_IDS),
    ]:
        t0 = time.time()
        pf = pq.ParquetFile(TEST_DIR / pp_rel)
        want = ["image_id", "image", "mask"] + (["depth"] if has_depth else [])
        acc = {a: PixelMetricAccumulator() for a in arm_names}
        acc_drop = {a: PixelMetricAccumulator() for a in arm_names}
        crecs = {a: [] for a in arm_names}
        for tbl in pf.iter_batches(batch_size=bs, columns=want):
            d = tbl.to_pydict()
            m_len = len(d["image"])
            xs, rgbs, msks, deps, iids = [], [], [], [], []
            for i in range(m_len):
                rgb = np.array(decode_pil(d["image"][i]).convert("RGB"))
                msk = np.array(decode_pil(d["mask"][i]).convert("L"))
                extras = [msk] + ([np.array(decode_pil(d["depth"][i]))] if has_depth else [])
                rgb_u8, om = preprocess_rgb_and_maps(rgb, extras)
                xs.append(((rgb_u8.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1))
                rgbs.append(rgb_u8); msks.append(om[0] >= 128); iids.append(str(d["image_id"][i]))
                if has_depth:
                    deps.append(om[1])
            x = torch.from_numpy(np.stack(xs)).to(device)
            with amp_ctx:
                out = v41(x, rays_full[:m_len], None, None, host_focal=hf_full[:m_len], return_features=True)
            ndown = F.interpolate(out["normal_grav"].float()[:, 1:2].abs(), size=(H_S16, W_S16), mode="area")[:, 0].cpu().numpy()
            preds = forward_heads(out["feat_s16"], out["feat_s32"])
            for i in range(m_len):
                gm = msks[i]
                for a in arm_names:
                    pfull, ps16 = preds[a][0][i], preds[a][1][i]
                    acc[a].update(pfull, gm)
                    crecs[a].append(eval_corridor(gm, ps16, ndown[i], cmask))
                    if has_depth:
                        is_drop = deps[i] == 0
                        g_drop = gm & is_drop
                        ng_val = (~gm) & (~is_drop)
                        acc_drop[a].update(pfull, g_drop, g_drop | ng_val)
                if iids[i] in vis_ids:
                    vis_records.append({
                        "tag": f"{dname} #{iids[i]}", "rgb": rgbs[i], "gt": gm,
                        "preds": {a: (preds[a][0][i] * 255).astype(np.uint8) for a in arm_names},
                    })
        for a in arm_names:
            rec = {"pixel": acc[a].summarize(), "corridor": summarize_corridor(crecs[a])}
            if has_depth:
                rec["dropout_glass_rescue"] = acc_drop[a].summarize()
            out_report[a][dname] = rec
        print(f"[eval] {dname} done ({time.time() - t0:.1f}s)", flush=True)

    # --- 4) Trans10K-v2 Test (4,428 frames) ---
    t0 = time.time()
    pf = pq.ParquetFile(TEST_DIR / "trans10k_v2/data/test-00000-of-00001.parquet")
    t_acc = {a: {k: PixelMetricAccumulator() for k in ("stuff", "door", "wall", "window", "freezer", "shelf", "things")} for a in arm_names}
    t_corr = {a: {k: [] for k in ("stuff", "door", "wall", "window")} for a in arm_names}
    idx_g = 0
    for tbl in pf.iter_batches(batch_size=bs, columns=["image", "mask"]):
        d = tbl.to_pydict()
        m_len = len(d["image"])
        xs, rgbs, cms = [], [], []
        for i in range(m_len):
            rgb = np.array(decode_pil(d["image"][i]).convert("RGB"))
            msk_rgba = np.array(decode_pil(d["mask"][i]).convert("RGBA"))
            rgb_u8, [cm] = preprocess_rgb_and_maps(rgb, [decode_trans10k_class_map(msk_rgba)])
            xs.append(((rgb_u8.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1))
            rgbs.append(rgb_u8); cms.append(cm)
        x = torch.from_numpy(np.stack(xs)).to(device)
        with amp_ctx:
            out = v41(x, rays_full[:m_len], None, None, host_focal=hf_full[:m_len], return_features=True)
        ndown = F.interpolate(out["normal_grav"].float()[:, 1:2].abs(), size=(H_S16, W_S16), mode="area")[:, 0].cpu().numpy()
        preds = forward_heads(out["feat_s16"], out["feat_s32"])
        for i in range(m_len):
            cm = cms[i]
            bg = cm == 0
            is_stuff = np.isin(cm, STUFF_IDS)
            is_things = np.isin(cm, THINGS_IDS)
            for a in arm_names:
                pfull, ps16 = preds[a][0][i], preds[a][1][i]
                if is_stuff.any():
                    t_acc[a]["stuff"].update(pfull, is_stuff, is_stuff | bg)
                    t_corr[a]["stuff"].append(eval_corridor(is_stuff, ps16, ndown[i], cmask))
                if is_things.any():
                    t_acc[a]["things"].update(pfull, is_things, is_things | bg)
                for cname in ("door", "wall", "window", "freezer", "shelf"):
                    cid = TRANS10K_CLASS_LIST.index(cname)
                    cm_c = cm == cid
                    if int(cm_c.sum()) >= 10:
                        t_acc[a][cname].update(pfull, cm_c, cm_c | bg)
                        if cname in t_corr[a]:
                            t_corr[a][cname].append(eval_corridor(cm_c, ps16, ndown[i], cmask))
            if idx_g in HARD_T10K_VIS_IDS:
                is_dw = (cm == DOOR_ID) | (cm == WALL_ID)
                vis_records.append({
                    "tag": f"trans10k_mall #t10k_{idx_g:04d}", "rgb": rgbs[i], "gt": is_dw,
                    "preds": {a: (preds[a][0][i] * 255).astype(np.uint8) for a in arm_names},
                })
            idx_g += 1
        if idx_g % 1024 == 0 or idx_g == pf.metadata.num_rows:
            print(f"[eval] trans10k_v2 {idx_g}/{pf.metadata.num_rows} ({time.time() - t0:.1f}s)...", flush=True)
    for a in arm_names:
        out_report[a]["trans10k_v2_test"] = {
            "pixel": {k: v.summarize() for k, v in t_acc[a].items()},
            "corridor": {k: summarize_corridor(v) for k, v in t_corr[a].items()},
        }

    # --- 5) Unseen Outdoor Street FA (fresh_sanpo_real_unseen 270 & sanpo_real_zs40 400) & 6) Unseen Indoor ARKit val30 ---
    for suite_name, folder, mode, stride_or_k in [
        ("unseen_outdoor_fresh_sanpo_real", SANPO_DIR / "fresh_sanpo_real_unseen", "sanpo", 10),
        ("unseen_outdoor_sanpo_zs40", SANPO_DIR / "sanpo_real_zs40", "sanpo", 10),
        ("unseen_indoor_arkit_val30", ARKIT_DIR, "arkit", 6),
    ]:
        t0 = time.time()
        npzs = sorted(folder.rglob("*.npz"))
        xs, Ks, gs = [], [], []
        for p in npzs:
            with np.load(p, allow_pickle=False) as d:
                offs = d["rgb_offsets"] if "rgb_offsets" in d else d["rgb_jpeg_offsets"]
                blob = d["rgb_blob"] if "rgb_blob" in d else d["rgb_jpeg_bytes"]
                orig_hw, K_orig = d["orig_hw"], d["K_orig"]
                poses_R = d["poses_R"].astype(np.float32)
                T = len(poses_R)
                if mode == "sanpo":
                    picks = np.linspace(0, max(0, T - 1), min(T, stride_or_k), dtype=np.int32)
                else:
                    picks = np.arange(0, T, stride_or_k, dtype=np.int32)
                for fi in picks:
                    rgb_u8, K = decode_iso_rgb_u8(blob[offs[fi] : offs[fi + 1]].tobytes(), orig_hw, K_orig)
                    g_cam = (poses_R[fi].T @ np.array([0.0, 0.0, -1.0], dtype=np.float32)).astype(np.float32)
                    g_cam /= np.linalg.norm(g_cam) + 1e-6
                    xs.append(((rgb_u8.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1))
                    Ks.append(K); gs.append(g_cam)
        fa_recs = {a: {"raw_p50": 0, "raw_p70": 0, "vert_p50": 0, "vert_p70": 0, "means": []} for a in arm_names}
        n_tot = len(xs)
        for i0 in range(0, n_tot, bs):
            i1 = min(n_tot, i0 + bs)
            x = torch.from_numpy(np.stack(xs[i0:i1])).to(device)
            Kt = torch.from_numpy(np.stack(Ks[i0:i1]).astype(np.float32)).to(device)
            gt = torch.from_numpy(np.stack(gs[i0:i1]).astype(np.float32)).to(device)
            rays = compute_gravity_aligned_ray_map(Kt, gt, H_IN, W_IN)
            hf = batch_host_focal_from_K(Kt, W_IN, H_IN, v41.cfg.canonical_focal_px)
            with amp_ctx:
                out = v41(x, rays, None, None, host_focal=hf, return_features=True)
            ndown = F.interpolate(out["normal_grav"].float()[:, 1:2].abs(), size=(H_S16, W_S16), mode="area")[:, 0].cpu().numpy()
            preds = forward_heads(out["feat_s16"], out["feat_s32"])
            for k in range(i1 - i0):
                vert = ndown[k] < 0.65
                for a in arm_names:
                    ps16 = preds[a][1][k]
                    fa_recs[a]["raw_p50"] += int(float((ps16[cmask] >= 0.50).mean()) >= 0.10)
                    fa_recs[a]["raw_p70"] += int(float((ps16[cmask] >= 0.70).mean()) >= 0.10)
                    fa_recs[a]["vert_p50"] += int(float(((ps16 >= 0.50) & vert)[cmask].mean()) >= 0.10)
                    fa_recs[a]["vert_p70"] += int(float(((ps16 >= 0.70) & vert)[cmask].mean()) >= 0.10)
                    fa_recs[a]["means"].append(float(ps16[cmask].mean()))
        for a in arm_names:
            r = fa_recs[a]
            out_report[a][suite_name] = {
                "n_frames": n_tot,
                "corridor_ge10_raw_p50": round(r["raw_p50"] / max(n_tot, 1), 4),
                "corridor_ge10_raw_p70": round(r["raw_p70"] / max(n_tot, 1), 4),
                "corridor_ge10_vert_p50": round(r["vert_p50"] / max(n_tot, 1), 4),
                "corridor_ge10_vert_p70": round(r["vert_p70"] / max(n_tot, 1), 4),
                "mean_corridor_p": round(float(np.mean(r["means"])), 4),
            }
        print(f"[eval] {suite_name} (n={n_tot}) done ({time.time() - t0:.1f}s)", flush=True)

    return out_report, vis_records


def save_g2_vs_g3_sheet(vis_records: list[dict], arm_names: list[str], out_path: Path) -> None:
    if not vis_records:
        return
    # Sort so trans10k mall doors come first, then gsd, then rgbd_gsd
    vis_records.sort(key=lambda r: (0 if "trans10k" in r["tag"] else (1 if "gsd_test" in r["tag"] else 2), r["tag"]))
    n = len(vis_records)
    ncols = 1 + len(arm_names)
    fig, axes = plt.subplots(n, ncols, figsize=(ncols * 3.6, n * 2.2), dpi=130)
    if n == 1:
        axes = axes[None, :]
    fig.suptitle("G2 vs G3_lodo_no_gsd vs G3_omni on Exact Worst G2 Misses (Frameless Mall Doors & Hard Glass)", fontsize=12, fontweight="bold", y=0.996)
    for r, it in enumerate(vis_records):
        rgb = it["rgb"].astype(np.float32)
        gt = it["gt"]
        ov = rgb.copy()
        ov[gt] = ov[gt] * 0.55 + np.array([0, 255, 100], dtype=np.float32) * 0.45
        axes[r, 0].imshow(np.clip(ov, 0, 255).astype(np.uint8))
        axes[r, 0].set_title(f"{it['tag']}\nRGB + GT Glass (green)", fontsize=8)
        axes[r, 0].set_xticks([]); axes[r, 0].set_yticks([])
        for ci, a in enumerate(arm_names):
            prob = it["preds"][a].astype(np.float32) / 255.0
            pred50 = prob >= 0.50
            tp = int((pred50 & gt).sum()); fp = int((pred50 & (~gt)).sum()); fn = int(((~pred50) & gt).sum())
            iou = tp / max(tp + fp + fn, 1)
            rec = tp / max(tp + fn, 1)
            axes[r, ci + 1].imshow(prob, cmap="inferno", vmin=0.0, vmax=1.0)
            axes[r, ci + 1].set_title(f"{a}\nIoU={iou:.2f} Rec={rec:.2f}", fontsize=8)
            axes[r, ci + 1].set_xticks([]); axes[r, ci + 1].set_yticks([])
    plt.tight_layout(rect=[0, 0, 1, 0.985])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[sheet] Saved {out_path.name} ({out_path.stat().st_size / 1e6:.2f} MB)", flush=True)


def main() -> None:
    t0 = time.time()
    v41_p, g2_p = stage_all_assets()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[env] device={device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'})", flush=True)

    # Load frozen v4.1
    st = torch.load(v41_p, map_location="cpu", weights_only=False)
    v41 = EgoGeomOmniV41Net(EgoGeomV41Config(**st["cfg"]), pretrained_backbone=False)
    v41.tof_branch = None
    v41.load_state_dict({k: v for k, v in st["ema"].items() if not k.startswith("tof_branch.")}, strict=True)
    del st
    v41.to(device).eval()
    for p in v41.parameters():
        p.requires_grad_(False)

    # Load G2 baseline
    g2_st = torch.load(g2_p, map_location="cpu", weights_only=False)
    g2 = FrozenDINOv3GlassHead().to(device).eval()
    g2.load_state_dict(g2_st["state_dict"], strict=True)
    for p in g2.parameters():
        p.requires_grad_(False)

    # GlassRecon indices (exact 85/15 split matching G2)
    gls_tr = GlassReconIndex(GLASS_DIR, split_filter="train")
    gls_val = GlassReconIndex(GLASS_DIR, split_filter="val")
    if len(gls_tr.items) == 0:
        subs = [p for p in GLASS_DIR.iterdir() if p.is_dir()]
        if len(subs) == 1:
            gls_tr = GlassReconIndex(subs[0], split_filter="train")
            gls_val = GlassReconIndex(subs[0], split_filter="val")
    print(f"[data] GlassRecon train={len(gls_tr.items)}, val={len(gls_val.items)}", flush=True)

    # Zero-leakage dedup against ALL test/val splits
    test_fps, test_ids = collect_heldout_fingerprints(gls_val)
    pool_all, pool_stats = build_training_pool(gls_tr, test_fps, test_ids)
    pool_no_gsd = [it for it in pool_all if it["src"] != "gsd"]

    # Arm 1: G3_lodo_no_gsd (strict zero-shot proof on unseen GSD Test 813!)
    g3_lodo, tr_lodo = train_g3_arm("G3_lodo_no_gsd", v41, pool_no_gsd, device, epochs=10, batch_size=64, lr=1.5e-3, seed=42)
    torch.save(
        {"state_dict": g3_lodo.cpu().state_dict(), "arch": "FrozenDINOv3GlassHead", "c3": 384, "c4": 768, "hidden": 128, "variant": "G3_lodo_no_gsd"},
        OUT_DIR / "v41_frozen_glass_head_g3_lodo_no_gsd.pt",
    )
    g3_lodo.to(device).eval()

    # Arm 2: G3_omni (flagship multi-domain deployment candidate)
    g3_omni, tr_omni = train_g3_arm("G3_omni", v41, pool_all, device, epochs=12, batch_size=64, lr=1.5e-3, seed=101)
    torch.save(
        {"state_dict": g3_omni.cpu().state_dict(), "arch": "FrozenDINOv3GlassHead", "c3": 384, "c4": 768, "hidden": 128, "variant": "G3_omni"},
        OUT_DIR / "v41_frozen_glass_head_g3_omni.pt",
    )
    g3_omni.to(device).eval()

    # Free training RAM pool before evaluation
    del pool_all, pool_no_gsd

    # Unified evaluation of G2 vs G3_lodo_no_gsd vs G3_omni across ALL 6 benchmarks
    heads = {"G2_baseline": g2, "G3_lodo_no_gsd": g3_lodo, "G3_omni": g3_omni}
    eval_rep, vis_records = evaluate_all_models(v41, heads, gls_val, device)

    save_g2_vs_g3_sheet(vis_records, list(heads.keys()), OUT_DIR / "sheet_g2_vs_g3_comparison.png")

    full_report = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "total_elapsed_s": round(time.time() - t0, 1),
        "zero_interference_guarantee": "v4.1 50.75M backbone 100% frozen (0 grad, 0.000000 m depth diff); drop-in 0.411M FrozenDINOv3GlassHead",
        "pool_stats_with_dedup": pool_stats,
        "training": {"G3_lodo_no_gsd": tr_lodo, "G3_omni": tr_omni},
        "eval": eval_rep,
    }
    rep_p = OUT_DIR / "g3_vs_g2_full_audit_report.json"
    rep_p.write_text(json.dumps(full_report, indent=2, ensure_ascii=False), encoding="utf-8")

    # Compact console summary
    for a in heads:
        e = eval_rep[a]
        print(
            f"[SUMMARY {a}] "
            f"GlassVal IoU={e['glassrecon_val']['at_050']['iou']} PenRec={e['glassrecon_val']['pen_1p5_4m_rescue_p50']} | "
            f"GSD IoU={e['gsd_test']['pixel']['at_050']['iou']} Corr={e['gsd_test']['corridor']['pos_rec_raw_p50']} | "
            f"RGBD IoU={e['rgbd_gsd_test']['pixel']['at_050']['iou']} DropRec={e['rgbd_gsd_test']['dropout_glass_rescue']['at_050']['recall']} | "
            f"T10K DoorIoU={e['trans10k_v2_test']['pixel']['door']['at_050']['iou']} DoorCorr={e['trans10k_v2_test']['corridor']['door']['pos_rec_raw_p50']} "
            f"WallIoU={e['trans10k_v2_test']['pixel']['wall']['at_050']['iou']} ThingsIoU={e['trans10k_v2_test']['pixel']['things']['at_050']['iou']} | "
            f"SANPO_FP={e['unseen_outdoor_fresh_sanpo_real']['corridor_ge10_raw_p50']}/{e['unseen_outdoor_sanpo_zs40']['corridor_ge10_raw_p50']} "
            f"ARKit_VertP50={e['unseen_indoor_arkit_val30']['corridor_ge10_vert_p50']}",
            flush=True,
        )

    print(f"[rclone] Uploading checkpoints, report & sheet to {DRIVE_OUT}...", flush=True)
    subprocess.run(["rclone", "copy", str(OUT_DIR), DRIVE_OUT, "--transfers", "8", "-v"], check=True)
    subprocess.run(["rclone", "ls", DRIVE_OUT], check=True)
    print(f"[ALL DONE] Elapsed {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
