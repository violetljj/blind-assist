"""Train & Audit `G3.1` Negative-Balanced Low-FA Multi-Domain Glass Head on 100% Frozen `EgoGeom-Omni v4.1`.

Direct follow-up to `G3` (`2026-12-05`):
  - Keeps 100% frozen v4.1 50.75M backbone (`0.000000 m` depth interference) and identical 0.411M
    `FrozenDINOv3GlassHead` drop-in architecture (identical S24U Hexagon v75 NPU latency).
  - Fixes G3's outdoor street FA rise (`SANPO-Real 0.00/0.25% -> 10.0/13.5%`) via 3 surgical upgrades:
      1) Expands diverse synthetic outdoor non-glass negatives from 400 -> ~3,200 frames
         (`fresh_sanpo_synth_unseen` + `sanpo_synth_287_v0` + `sanpo_synth_extra450_v0`) and restores
         outdoor negative epoch share to 30% (`G31_bal_omni`) and 38% (`G31_strict_fa`).
      2) Removes G3's upward logit bias (`pos_weight: 1.8 -> 1.0 / 0.80`) and adds an explicit
         per-frame Top-10% false-alarm suppression loss on all pure-negative frames (`y.max()==0`),
         directly optimizing the deployed `corridor >= 10%` alert contract.
      3) Restrains `GSD Train` exterior facade share (10% / 6%) and boosts GSD-S hard-negative weight
         on reflective floors/mirrors/doors/TVs/cabinets/blinds to 2.0x.
  - Compares `G2_baseline`, `G31_bal_omni`, and `G31_strict_fa` across all 6 domains + exports
    visual forensic sheets for BOTH frameless mall doors AND top unseen `SANPO-Real` street triggers!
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
OUT_DIR = WORK / "out_g31_lowfa_v0"

DRIVE_TEST_DATA = "gdrive:BlindAssist/datasets/public_glass_zeroshot_v0"
DRIVE_OUT = "gdrive:BlindAssist/runs/egogeom_cane_blind_band_probe/g31_lowfa_v0"

H_IN, W_IN = 288, 384
H_S16, W_S16 = H_IN // 16, W_IN // 16  # 18, 24
HIST_BINS = 1001

GSDS_CLASS_GLASS = 2
GSDS_HARD_NEG_IDS = (3, 5, 9, 11, 13, 20, 21)

TRANS10K_CLASSES = {
    "background": (0, 0, 0), "box": (4, 250, 7), "bottle": (150, 5, 61), "window": (204, 255, 4),
    "eyeglass": (140, 140, 140), "freezer": (6, 230, 230), "jar_kettle": (235, 255, 7),
    "door": (120, 120, 120), "cup": (255, 51, 7), "wall": (224, 5, 255),
    "bowl": (204, 5, 255), "shelf": (120, 120, 70),
}
TRANS10K_STUFF = ("door", "wall", "window", "freezer", "shelf")
TRANS10K_THINGS = ("cup", "bottle", "jar_kettle", "box", "eyeglass", "bowl")
TRANS10K_CLASS_LIST = list(TRANS10K_CLASSES.keys())
STUFF_IDS = tuple(TRANS10K_CLASS_LIST.index(c) for c in TRANS10K_STUFF)
THINGS_IDS = tuple(TRANS10K_CLASS_LIST.index(c) for c in TRANS10K_THINGS)
DOOR_ID = TRANS10K_CLASS_LIST.index("door")
WALL_ID = TRANS10K_CLASS_LIST.index("wall")

HARD_T10K_VIS_IDS = {449, 526, 468, 467, 538, 291}
HARD_GSD_VIS_IDS = {"16294122076_3e15689f82_b", "165655309_8aaf201428_h"}
HARD_RGBD_VIS_IDS = {"00003660", "00003208"}


class FrozenDINOv3GlassHead(nn.Module):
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
        tf.extractall(dst, filter="data")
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

    if not (TEST_DIR / "trans10k_v2/data/test-00000-of-00001.parquet").exists():
        print("[stage] Pulling archived public glass test splits from Drive...", flush=True)
        rclone_copy(DRIVE_TEST_DATA, TEST_DIR)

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

    if not (GLASS_DIR / ".done_glassrecon").exists():
        print("[stage] Pulling GlassRecon v1 (9.56 GB) from Drive...", flush=True)
        rclone_copy("gdrive:BlindAssist/datasets/glassrecon_v1/glassrecon_release.zip", TAR_DIR / "glassrecon")
        zpath = TAR_DIR / "glassrecon/glassrecon_release.zip"
        print("[stage] Extracting GlassRecon...", flush=True)
        with zipfile.ZipFile(zpath, "r") as zf:
            zf.extractall(GLASS_DIR)
        zpath.unlink(missing_ok=True)
        (GLASS_DIR / ".done_glassrecon").write_text("ok\n", encoding="utf-8")

    # Diverse outdoor synthetic non-glass negatives (100% synthetic -> ZERO overlap with SANPO-Real!)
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

    print("[stage] Pulling 8 diverse SANPO-Synth shards (287 + extra450) for outdoor non-glass negatives...", flush=True)
    for folder_remote, sub_local, shards in [
        ("sanpo_synth_287_v0", "sanpo_synth_287", ("shard_000.tar", "shard_001.tar", "shard_002.tar", "shard_003.tar")),
        ("sanpo_synth_extra450_v0", "sanpo_synth_extra450", ("shard_000.tar", "shard_001.tar", "shard_002.tar", "shard_003.tar")),
    ]:
        for sh in shards:
            if not (SANPO_DIR / sub_local / f".done_{sh}").exists():
                rclone_copy(f"gdrive:BlindAssist/datasets/{folder_remote}/{sh}", TAR_DIR / sub_local)
                extract_tar(TAR_DIR / sub_local / sh, SANPO_DIR / sub_local)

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
    return max(0, (h - ch) // 2), max(0, (w - cw) // 2), ch, cw


def preprocess_rgb_and_maps(rgb: np.ndarray, maps: list[np.ndarray]) -> tuple[np.ndarray, list[np.ndarray]]:
    h, w = rgb.shape[:2]
    y0, x0, ch, cw = center_crop_43_coords(h, w)
    rgb_c = rgb[y0 : y0 + ch, x0 : x0 + cw]
    rgb_rs = cv2.resize(rgb_c, (W_IN, H_IN), interpolation=cv2.INTER_AREA if W_IN < cw else cv2.INTER_LINEAR)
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
    return hashlib.md5((small >= np.median(small)).astype(np.uint8).tobytes()).hexdigest()[:16]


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
    t0 = time.time()
    fps: set[str] = set()
    ids: set[str] = set()
    for idx in range(len(gls_val.items)):
        raw = gls_val.load(idx)
        rgb_rs, _ = preprocess_rgb_and_maps(raw["rgb"], [])
        fps.add(img_fingerprint(rgb_rs))
    for sub in ("gsd", "rgbd_gsd", "gsd_s", "trans10k_v2"):
        pf = pq.ParquetFile(TEST_DIR / sub / "data/test-00000-of-00001.parquet")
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
    print(f"[dedup] Indexed {len(fps)} held-out fingerprints & {len(ids)} test IDs in {time.time() - t0:.1f}s", flush=True)
    return fps, ids


def build_training_pool(gls_tr: GlassReconIndex, test_fps: set[str], test_ids: set[str]) -> tuple[list[dict], dict]:
    t0 = time.time()
    pool: list[dict] = []
    stats = {}

    # 1) GlassRecon Train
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
        pool.append({"bucket": "glassrecon", "rgb": rgb_u8, "y": y18.astype(np.float16), "w": w18.astype(np.float16), "is_neg": False})
        kept += 1
    stats["glassrecon_train"] = {"kept": kept, "dropped_leak": dropped}

    # 2) GSD Train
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
            pool.append({"bucket": "gsd", "rgb": rgb_u8, "y": y18.astype(np.float16), "w": w18.astype(np.float16), "is_neg": False})
            kept += 1
    stats["gsd_train"] = {"kept": kept, "dropped_leak": dropped}

    # 3) GSD-S Train (ignore seg==2 & mask==0; 2.0x hard-neg on reflective floors/mirrors/doors/TVs/blinds)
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
                ignore_px = (~gm) & (seg_rs == GSDS_CLASS_GLASS)
                hard_neg_px = (~gm) & np.isin(seg_rs, GSDS_HARD_NEG_IDS)
                w_full = np.ones((H_IN, W_IN), dtype=np.float32)
                w_full[hard_neg_px] = 2.0
                w_full[ignore_px] = 0.0
                y18 = cv2.resize(gm.astype(np.float32), (W_S16, H_S16), interpolation=cv2.INTER_AREA)
                w18 = cv2.resize(w_full, (W_S16, H_S16), interpolation=cv2.INTER_AREA)
                pool.append({"bucket": "gsd_s", "rgb": rgb_u8, "y": y18.astype(np.float16), "w": w18.astype(np.float16), "is_neg": False})
                kept += 1
    stats["gsd_s_train"] = {"kept": kept, "dropped_leak": dropped}

    # 4) Trans10K-v2 Train (Stuff=1.0, Things=0.0 w=1.5)
    kept_dw, kept_oth, kept_neg, dropped = 0, 0, 0, 0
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
                has_dw = bool(((cm == DOOR_ID) | (cm == WALL_ID)).sum() >= 30)
                w_full = np.ones((H_IN, W_IN), dtype=np.float32)
                w_full[is_things] = 1.5
                y18 = cv2.resize(is_stuff.astype(np.float32), (W_S16, H_S16), interpolation=cv2.INTER_AREA)
                w18 = cv2.resize(w_full, (W_S16, H_S16), interpolation=cv2.INTER_AREA)
                if is_stuff.any():
                    bkt = "t10k_dw" if has_dw else "t10k_stuff_other"
                    if has_dw:
                        kept_dw += 1
                    else:
                        kept_oth += 1
                    pool.append({"bucket": bkt, "rgb": rgb_u8, "y": y18.astype(np.float16), "w": w18.astype(np.float16), "is_neg": False})
                else:
                    kept_neg += 1
                    pool.append({"bucket": "t10k_things_neg", "rgb": rgb_u8, "y": y18.astype(np.float16), "w": w18.astype(np.float16), "is_neg": True})
    stats["trans10k_train"] = {"kept_door_wall": kept_dw, "kept_stuff_other": kept_oth, "kept_things_neg": kept_neg, "dropped_leak": dropped}

    # 5) Diverse Outdoor Synthetic Non-Glass Negatives (~3,200 frames across 3 synthetic pools)
    kept_syn = 0
    for sub_name, k_per_clip in [
        ("fresh_sanpo_synth_unseen", 8),
        ("sanpo_synth_287", 12),
        ("sanpo_synth_extra450", 12),
    ]:
        for p in sorted((SANPO_DIR / sub_name).rglob("*.npz")):
            with np.load(p, allow_pickle=False) as d:
                offs = d["rgb_offsets"] if "rgb_offsets" in d else d["rgb_jpeg_offsets"]
                blob = d["rgb_blob"] if "rgb_blob" in d else d["rgb_jpeg_bytes"]
                orig_hw, K_orig = d["orig_hw"], d["K_orig"]
                T = len(d["poses_R"])
                picks = np.linspace(0, max(0, T - 1), min(T, k_per_clip), dtype=np.int32)
                for fi in picks:
                    rgb_u8, _ = decode_iso_rgb_u8(blob[offs[fi] : offs[fi + 1]].tobytes(), orig_hw, K_orig)
                    y18 = np.zeros((H_S16, W_S16), dtype=np.float16)
                    w18 = np.full((H_S16, W_S16), 2.0, dtype=np.float16)
                    pool.append({"bucket": "outdoor_synth_neg", "rgb": rgb_u8, "y": y18, "w": w18, "is_neg": True})
                    kept_syn += 1
    stats["outdoor_synth_neg_train"] = {"kept": kept_syn}
    print(f"[pool] stats={json.dumps(stats)} | TOTAL={len(pool)} in {time.time() - t0:.1f}s", flush=True)
    return pool, stats


class GlassAugDataset(Dataset):
    def __init__(self, items: list[dict]):
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        it = self.items[idx]
        rgb = it["rgb"].copy()
        y = it["y"].astype(np.float32).copy()
        w = it["w"].astype(np.float32).copy()
        is_neg = 1.0 if it["is_neg"] else 0.0

        if random.random() < 0.5:
            rgb = rgb[:, ::-1, :].copy()
            y = y[:, ::-1].copy()
            w = w[:, ::-1].copy()

        rgb_f = rgb.astype(np.float32) / 255.0
        if random.random() < 0.8:
            gain = random.uniform(0.20, 0.55) if random.random() < 0.25 else random.uniform(0.65, 1.25)
            gamma = random.uniform(0.80, 1.25)
            rgb_f = np.power(np.clip(rgb_f, 1e-4, 1.0), gamma) * gain
            tint = np.array([random.uniform(0.92, 1.08) for _ in range(3)], dtype=np.float32)
            rgb_f = np.clip(rgb_f * tint, 0.0, 1.0)
        if random.random() < 0.15:
            rgb_f = cv2.GaussianBlur(rgb_f, (3, 3), sigmaX=random.uniform(0.4, 1.0))

        rgb_n = ((rgb_f - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1).astype(np.float32)
        return torch.from_numpy(rgb_n), torch.from_numpy(y).unsqueeze(0), torch.from_numpy(w).unsqueeze(0), torch.tensor(is_neg, dtype=torch.float32)


def make_bucket_weights(items: list[dict], bucket_shares: dict[str, float]) -> list[float]:
    counts: dict[str, int] = {}
    for it in items:
        counts[it["bucket"]] = counts.get(it["bucket"], 0) + 1
    return [bucket_shares.get(it["bucket"], 0.0) / max(counts[it["bucket"]], 1) for it in items]


def train_g31_arm(
    arm_name: str,
    v41: EgoGeomOmniV41Net,
    items: list[dict],
    bucket_shares: dict[str, float],
    pos_weight_val: float,
    topk_neg_weight: float,
    device: torch.device,
    epochs: int = 10,
    samples_per_epoch: int = 11520,
    batch_size: int = 64,
    lr: float = 1.5e-3,
    seed: int = 42,
) -> tuple[FrozenDINOv3GlassHead, dict]:
    t0 = time.time()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    ds = GlassAugDataset(items)
    sw = make_bucket_weights(items, bucket_shares)
    sampler = WeightedRandomSampler(sw, num_samples=samples_per_epoch, replacement=True)
    loader = DataLoader(ds, batch_size=batch_size, sampler=sampler, num_workers=4, pin_memory=True, drop_last=True)

    head = FrozenDINOv3GlassHead().to(device).train()
    ema_head = copy.deepcopy(head).eval()
    for p in ema_head.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    pos_w = torch.tensor([pos_weight_val], device=device)
    use_bf16 = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8
    amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else contextlib.nullcontext()

    history = []
    step = 0
    k_top = max(1, int(round(0.10 * H_S16 * W_S16)))  # top-10% cells (~43 cells on 18x24)

    for ep in range(1, epochs + 1):
        ep_t0 = time.time()
        head.train()
        loss_sum, neg_top_sum, nb = 0.0, 0.0, 0
        for x, y, w, is_neg in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            w = w.to(device, non_blocking=True)
            is_neg = is_neg.to(device, non_blocking=True)

            with torch.no_grad(), amp_ctx:
                _, _, f3, f4 = v41.enc(x)
            logits = head(f3.float(), f4.float())

            bce_map = F.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_w, reduction="none")
            bce = (bce_map * w).sum() / w.sum().clamp_min(1.0)

            # Soft-Dice computed ONLY on glass-containing frames (avoids diluting negative frames)
            valid = (w > 0.01).float()
            probs = torch.sigmoid(logits)
            pos_frame = (is_neg < 0.5)
            if pos_frame.any():
                pv = probs[pos_frame] * valid[pos_frame]
                yv = y[pos_frame] * valid[pos_frame]
                inter = (pv * yv).sum(dim=(1, 2, 3))
                denom = pv.sum(dim=(1, 2, 3)) + yv.sum(dim=(1, 2, 3)) + 1.0
                dice = (1.0 - (2.0 * inter + 1.0) / denom).mean()
            else:
                dice = logits.new_tensor(0.0)

            # Per-frame Top-10% false-alarm suppression on pure-negative frames (directly matches >=10% corridor alert!)
            neg_frame = (is_neg > 0.5)
            if neg_frame.any():
                neg_logits_flat = logits[neg_frame].flatten(1)
                top_lg, _ = torch.topk(neg_logits_flat, k=k_top, dim=1)
                neg_top_loss = F.binary_cross_entropy_with_logits(top_lg, torch.zeros_like(top_lg))
            else:
                neg_top_loss = logits.new_tensor(0.0)

            loss = bce + 0.5 * dice + topk_neg_weight * neg_top_loss

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 2.0)
            opt.step()

            step += 1
            decay = min(0.99, (1.0 + step) / (10.0 + step))
            with torch.no_grad():
                for pe, p in zip(ema_head.parameters(), head.parameters()):
                    pe.mul_(decay).add_(p, alpha=1.0 - decay)

            loss_sum += float(loss.item())
            neg_top_sum += float(neg_top_loss.item())
            nb += 1
        sched.step()
        avg_l = loss_sum / max(nb, 1)
        avg_nt = neg_top_sum / max(nb, 1)
        history.append({"epoch": ep, "loss": round(avg_l, 4), "neg_top10_bce": round(avg_nt, 4), "sec": round(time.time() - ep_t0, 1)})
        print(f"[{arm_name}] ep {ep:02d}/{epochs} | loss={avg_l:.4f} | neg_top10={avg_nt:.4f} | {time.time() - ep_t0:.1f}s", flush=True)

    ema_head.eval()
    return ema_head, {
        "epochs": epochs, "samples_per_epoch": samples_per_epoch,
        "pos_weight": pos_weight_val, "topk_neg_weight": topk_neg_weight,
        "bucket_shares": bucket_shares, "elapsed_s": round(time.time() - t0, 1), "history": history,
    }


class PixelMetricAccumulator:
    def __init__(self) -> None:
        self.pos_hist = np.zeros(HIST_BINS, dtype=np.int64)
        self.neg_hist = np.zeros(HIST_BINS, dtype=np.int64)
        self.abs_err_sum = 0.0
        self.n_pos = 0
        self.n_neg = 0

    def update(self, probs: np.ndarray, mask_bool: np.ndarray, valid_bool: np.ndarray | None = None) -> None:
        p = probs.reshape(-1); m = mask_bool.reshape(-1)
        if valid_bool is not None:
            v = valid_bool.reshape(-1); p = p[v]; m = m[v]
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
        tpr = tp_ge / float(self.n_pos); fpr = fp_ge / float(self.n_neg)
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
    return compute_gravity_aligned_ray_map(K_t, g_t, H_IN, W_IN), batch_host_focal_from_K(K_t, W_IN, H_IN)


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
) -> tuple[dict, list[dict], list[dict]]:
    arm_names = list(heads.keys())
    for h in heads.values():
        h.eval()
    use_bf16 = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8
    amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else contextlib.nullcontext()
    cmask = corridor_mask_s16()
    bs = 32
    rays_full, hf_full = make_neutral_rays_and_focal(device, bs)
    out_report: dict[str, dict] = {a: {} for a in arm_names}
    vis_doors: list[dict] = []
    vis_sanpo_top: list[dict] = []

    def forward_heads(f3: torch.Tensor, f4: torch.Tensor) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        res = {}
        f3f, f4f = f3.float(), f4.float()
        for a, h in heads.items():
            lg = h(f3f, f4f)
            ps16 = torch.sigmoid(lg)[:, 0].cpu().numpy()
            pfull = torch.sigmoid(F.interpolate(lg, size=(H_IN, W_IN), mode="bilinear", align_corners=False))[:, 0].cpu().numpy()
            res[a] = (pfull, ps16)
        return res

    # 1) GlassRecon Val
    t0 = time.time()
    gr_acc = {a: PixelMetricAccumulator() for a in arm_names}
    gr_pen_p = {a: [] for a in arm_names}; gr_opq_p = {a: [] for a in arm_names}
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
                if pen.any(): gr_pen_p[a].append(pf[pen])
                if opq.any(): gr_opq_p[a].append(pf[opq][::4])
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

    # 2) GSD Test & 3) RGBD-GSD Test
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
                if has_depth: deps.append(om[1])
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
                        is_drop = deps[i] == 0; g_drop = gm & is_drop; ng_val = (~gm) & (~is_drop)
                        acc_drop[a].update(pfull, g_drop, g_drop | ng_val)
                if iids[i] in vis_ids:
                    vis_doors.append({"tag": f"{dname} #{iids[i]}", "rgb": rgbs[i], "gt": gm, "preds": {a: (preds[a][0][i] * 255).astype(np.uint8) for a in arm_names}})
        for a in arm_names:
            rec = {"pixel": acc[a].summarize(), "corridor": summarize_corridor(crecs[a])}
            if has_depth: rec["dropout_glass_rescue"] = acc_drop[a].summarize()
            out_report[a][dname] = rec
        print(f"[eval] {dname} done ({time.time() - t0:.1f}s)", flush=True)

    # 4) Trans10K-v2 Test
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
            cm = cms[i]; bg = cm == 0
            is_stuff = np.isin(cm, STUFF_IDS); is_things = np.isin(cm, THINGS_IDS)
            for a in arm_names:
                pfull, ps16 = preds[a][0][i], preds[a][1][i]
                if is_stuff.any():
                    t_acc[a]["stuff"].update(pfull, is_stuff, is_stuff | bg)
                    t_corr[a]["stuff"].append(eval_corridor(is_stuff, ps16, ndown[i], cmask))
                if is_things.any():
                    t_acc[a]["things"].update(pfull, is_things, is_things | bg)
                for cname in ("door", "wall", "window", "freezer", "shelf"):
                    cm_c = cm == TRANS10K_CLASS_LIST.index(cname)
                    if int(cm_c.sum()) >= 10:
                        t_acc[a][cname].update(pfull, cm_c, cm_c | bg)
                        if cname in t_corr[a]:
                            t_corr[a][cname].append(eval_corridor(cm_c, ps16, ndown[i], cmask))
            if idx_g in HARD_T10K_VIS_IDS:
                vis_doors.append({"tag": f"trans10k_mall #t10k_{idx_g:04d}", "rgb": rgbs[i], "gt": (cm == DOOR_ID) | (cm == WALL_ID), "preds": {a: (preds[a][0][i] * 255).astype(np.uint8) for a in arm_names}})
            idx_g += 1
        if idx_g % 1024 == 0 or idx_g == pf.metadata.num_rows:
            print(f"[eval] trans10k_v2 {idx_g}/{pf.metadata.num_rows} ({time.time() - t0:.1f}s)...", flush=True)
    for a in arm_names:
        out_report[a]["trans10k_v2_test"] = {
            "pixel": {k: v.summarize() for k, v in t_acc[a].items()},
            "corridor": {k: summarize_corridor(v) for k, v in t_corr[a].items()},
        }

    # 5) Unseen Outdoor Street FA & 6) Unseen Indoor ARKit val30
    sanpo_candidates = []
    for suite_name, folder, mode, stride_or_k in [
        ("unseen_outdoor_fresh_sanpo_real", SANPO_DIR / "fresh_sanpo_real_unseen", "sanpo", 10),
        ("unseen_outdoor_sanpo_zs40", SANPO_DIR / "sanpo_real_zs40", "sanpo", 10),
        ("unseen_indoor_arkit_val30", ARKIT_DIR, "arkit", 6),
    ]:
        t0 = time.time()
        xs, Ks, gs, rgbs, tags = [], [], [], [], []
        for p in sorted(folder.rglob("*.npz")):
            with np.load(p, allow_pickle=False) as d:
                offs = d["rgb_offsets"] if "rgb_offsets" in d else d["rgb_jpeg_offsets"]
                blob = d["rgb_blob"] if "rgb_blob" in d else d["rgb_jpeg_bytes"]
                orig_hw, K_orig = d["orig_hw"], d["K_orig"]
                poses_R = d["poses_R"].astype(np.float32)
                T = len(poses_R)
                picks = np.linspace(0, max(0, T - 1), min(T, stride_or_k), dtype=np.int32) if mode == "sanpo" else np.arange(0, T, stride_or_k, dtype=np.int32)
                for fi in picks:
                    rgb_u8, K = decode_iso_rgb_u8(blob[offs[fi] : offs[fi + 1]].tobytes(), orig_hw, K_orig)
                    g_cam = (poses_R[fi].T @ np.array([0.0, 0.0, -1.0], dtype=np.float32)).astype(np.float32)
                    g_cam /= np.linalg.norm(g_cam) + 1e-6
                    xs.append(((rgb_u8.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1))
                    Ks.append(K); gs.append(g_cam); rgbs.append(rgb_u8); tags.append(f"{suite_name.split('_')[-1]} {p.stem[:10]}#{int(fi)}")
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
                if mode == "sanpo":
                    score_bal = float((preds["G31_bal_omni"][1][k][cmask] >= 0.50).mean())
                    if score_bal > 0.02:
                        sanpo_candidates.append({
                            "tag": tags[i0 + k], "score": score_bal, "rgb": rgbs[i0 + k],
                            "preds": {a: (preds[a][0][k] * 255).astype(np.uint8) for a in arm_names},
                            "c50": {a: float((preds[a][1][k][cmask] >= 0.50).mean()) for a in arm_names},
                        })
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

    sanpo_candidates.sort(key=lambda x: -x["score"])
    vis_sanpo_top = sanpo_candidates[:8]
    return out_report, vis_doors, vis_sanpo_top


def save_doors_sheet(vis_records: list[dict], arm_names: list[str], out_path: Path) -> None:
    if not vis_records:
        return
    vis_records.sort(key=lambda r: (0 if "trans10k" in r["tag"] else (1 if "gsd_test" in r["tag"] else 2), r["tag"]))
    n = len(vis_records); ncols = 1 + len(arm_names)
    fig, axes = plt.subplots(n, ncols, figsize=(ncols * 3.6, n * 2.2), dpi=130)
    if n == 1: axes = axes[None, :]
    fig.suptitle("G2 vs G3.1_bal_omni vs G3.1_strict_fa on Worst G2 Misses (Frameless Mall Doors & Dim Glass)", fontsize=12, fontweight="bold", y=0.996)
    for r, it in enumerate(vis_records):
        ov = it["rgb"].astype(np.float32).copy()
        gt = it["gt"]
        ov[gt] = ov[gt] * 0.55 + np.array([0, 255, 100], dtype=np.float32) * 0.45
        axes[r, 0].imshow(np.clip(ov, 0, 255).astype(np.uint8))
        axes[r, 0].set_title(f"{it['tag']}\nRGB + GT Glass", fontsize=8)
        axes[r, 0].set_xticks([]); axes[r, 0].set_yticks([])
        for ci, a in enumerate(arm_names):
            prob = it["preds"][a].astype(np.float32) / 255.0
            p50 = prob >= 0.50
            tp = int((p50 & gt).sum()); fp = int((p50 & (~gt)).sum()); fn = int(((~p50) & gt).sum())
            axes[r, ci + 1].imshow(prob, cmap="inferno", vmin=0.0, vmax=1.0)
            axes[r, ci + 1].set_title(f"{a}\nIoU={tp/max(tp+fp+fn,1):.2f} Rec={tp/max(tp+fn,1):.2f}", fontsize=8)
            axes[r, ci + 1].set_xticks([]); axes[r, ci + 1].set_yticks([])
    plt.tight_layout(rect=[0, 0, 1, 0.985])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def save_sanpo_fa_sheet(vis_records: list[dict], arm_names: list[str], out_path: Path) -> None:
    if not vis_records:
        return
    n = len(vis_records); ncols = 1 + len(arm_names)
    fig, axes = plt.subplots(n, ncols, figsize=(ncols * 3.6, n * 2.2), dpi=130)
    if n == 1: axes = axes[None, :]
    fig.suptitle("Top Unseen Real Street Responses on SANPO-Real (670 Frames) — True Street Glass vs False Alarms", fontsize=12, fontweight="bold", y=0.996)
    for r, it in enumerate(vis_records):
        axes[r, 0].imshow(it["rgb"])
        axes[r, 0].set_title(f"{it['tag']}\nUnseen Real Street RGB", fontsize=8)
        axes[r, 0].set_xticks([]); axes[r, 0].set_yticks([])
        for ci, a in enumerate(arm_names):
            prob = it["preds"][a].astype(np.float32) / 255.0
            axes[r, ci + 1].imshow(prob, cmap="inferno", vmin=0.0, vmax=1.0)
            axes[r, ci + 1].set_title(f"{a}\nCorrP50={it['c50'][a]:.0%}", fontsize=8)
            axes[r, ci + 1].set_xticks([]); axes[r, ci + 1].set_yticks([])
    plt.tight_layout(rect=[0, 0, 1, 0.985])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    v41_p, g2_p = stage_all_assets()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[env] device={device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'})", flush=True)

    st = torch.load(v41_p, map_location="cpu", weights_only=False)
    v41 = EgoGeomOmniV41Net(EgoGeomV41Config(**st["cfg"]), pretrained_backbone=False)
    v41.tof_branch = None
    v41.load_state_dict({k: v for k, v in st["ema"].items() if not k.startswith("tof_branch.")}, strict=True)
    del st
    v41.to(device).eval()
    for p in v41.parameters():
        p.requires_grad_(False)

    g2_st = torch.load(g2_p, map_location="cpu", weights_only=False)
    g2 = FrozenDINOv3GlassHead().to(device).eval()
    g2.load_state_dict(g2_st["state_dict"], strict=True)
    for p in g2.parameters():
        p.requires_grad_(False)

    gls_tr = GlassReconIndex(GLASS_DIR, split_filter="train")
    gls_val = GlassReconIndex(GLASS_DIR, split_filter="val")
    if len(gls_tr.items) == 0:
        subs = [p for p in GLASS_DIR.iterdir() if p.is_dir()]
        if len(subs) == 1:
            gls_tr = GlassReconIndex(subs[0], split_filter="train")
            gls_val = GlassReconIndex(subs[0], split_filter="val")

    test_fps, test_ids = collect_heldout_fingerprints(gls_val)
    pool_all, pool_stats = build_training_pool(gls_tr, test_fps, test_ids)

    # Arm 1: G31_bal_omni (30% outdoor synth neg, 10% things neg, 10% GSD, 18% Trans10K stuff, 20% GSD-S, 12% GlassRecon)
    shares_bal = {
        "outdoor_synth_neg": 0.30, "t10k_things_neg": 0.10, "glassrecon": 0.12,
        "gsd_s": 0.20, "t10k_dw": 0.15, "t10k_stuff_other": 0.03, "gsd": 0.10,
    }
    g31_bal, tr_bal = train_g31_arm(
        "G31_bal_omni", v41, pool_all, shares_bal, pos_weight_val=1.0, topk_neg_weight=1.2,
        device=device, epochs=10, samples_per_epoch=11520, batch_size=64, lr=1.5e-3, seed=42,
    )
    torch.save(
        {"state_dict": g31_bal.cpu().state_dict(), "arch": "FrozenDINOv3GlassHead", "c3": 384, "c4": 768, "hidden": 128, "variant": "G31_bal_omni"},
        OUT_DIR / "v41_frozen_glass_head_g31_bal_omni.pt",
    )
    g31_bal.to(device).eval()

    # Arm 2: G31_strict_fa (38% outdoor synth neg, 12% things neg, 6% GSD, pos_weight=0.80, topk_neg=2.0)
    shares_strict = {
        "outdoor_synth_neg": 0.38, "t10k_things_neg": 0.12, "glassrecon": 0.11,
        "gsd_s": 0.17, "t10k_dw": 0.13, "t10k_stuff_other": 0.03, "gsd": 0.06,
    }
    g31_strict, tr_strict = train_g31_arm(
        "G31_strict_fa", v41, pool_all, shares_strict, pos_weight_val=0.80, topk_neg_weight=2.0,
        device=device, epochs=10, samples_per_epoch=11520, batch_size=64, lr=1.5e-3, seed=101,
    )
    torch.save(
        {"state_dict": g31_strict.cpu().state_dict(), "arch": "FrozenDINOv3GlassHead", "c3": 384, "c4": 768, "hidden": 128, "variant": "G31_strict_fa"},
        OUT_DIR / "v41_frozen_glass_head_g31_strict_fa.pt",
    )
    g31_strict.to(device).eval()

    del pool_all

    heads = {"G2_baseline": g2, "G31_bal_omni": g31_bal, "G31_strict_fa": g31_strict}
    eval_rep, vis_doors, vis_sanpo = evaluate_all_models(v41, heads, gls_val, device)

    save_doors_sheet(vis_doors, list(heads.keys()), OUT_DIR / "sheet_g31_mall_doors.png")
    save_sanpo_fa_sheet(vis_sanpo, list(heads.keys()), OUT_DIR / "sheet_g31_sanpo_top_triggers.png")

    full_report = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "total_elapsed_s": round(time.time() - t0, 1),
        "pool_stats_with_dedup": pool_stats,
        "training": {"G31_bal_omni": tr_bal, "G31_strict_fa": tr_strict},
        "eval": eval_rep,
    }
    (OUT_DIR / "g31_vs_g2_full_audit_report.json").write_text(json.dumps(full_report, indent=2, ensure_ascii=False), encoding="utf-8")

    for a in heads:
        e = eval_rep[a]
        print(
            f"[SUMMARY {a}] "
            f"GlassVal IoU={e['glassrecon_val']['at_050']['iou']} PenRec={e['glassrecon_val']['pen_1p5_4m_rescue_p50']} | "
            f"GSD IoU={e['gsd_test']['pixel']['at_050']['iou']} Corr={e['gsd_test']['corridor']['pos_rec_raw_p50']} | "
            f"RGBD IoU={e['rgbd_gsd_test']['pixel']['at_050']['iou']} DropRec={e['rgbd_gsd_test']['dropout_glass_rescue']['at_050']['recall']} | "
            f"T10K DoorIoU={e['trans10k_v2_test']['pixel']['door']['at_050']['iou']} DoorCorr={e['trans10k_v2_test']['corridor']['door']['pos_rec_raw_p50']} "
            f"WallIoU={e['trans10k_v2_test']['pixel']['wall']['at_050']['iou']} ThingsIoU={e['trans10k_v2_test']['pixel']['things']['at_050']['iou']} | "
            f"SANPO_P50={e['unseen_outdoor_fresh_sanpo_real']['corridor_ge10_raw_p50']}/{e['unseen_outdoor_sanpo_zs40']['corridor_ge10_raw_p50']} "
            f"SANPO_VP70={e['unseen_outdoor_fresh_sanpo_real']['corridor_ge10_vert_p70']}/{e['unseen_outdoor_sanpo_zs40']['corridor_ge10_vert_p70']} "
            f"ARKit_VP50={e['unseen_indoor_arkit_val30']['corridor_ge10_vert_p50']}",
            flush=True,
        )

    print(f"[rclone] Uploading G3.1 checkpoints, report & sheets to {DRIVE_OUT}...", flush=True)
    subprocess.run(["rclone", "copy", str(OUT_DIR), DRIVE_OUT, "--transfers", "8", "-v"], check=True)
    subprocess.run(["rclone", "ls", DRIVE_OUT], check=True)
    print(f"[ALL DONE] Elapsed {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
