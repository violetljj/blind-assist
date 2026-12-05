"""Zero-Shot Cross-Dataset Audit of Frozen `EgoGeom-Omni v4.1 + G2` Glass Head on 4 Public Glass Benchmarks.

Strict EXPLORE zero-shot evaluation (ZERO fine-tuning, ZERO weight changes, ZERO overlap with GlassRecon train):
  1. GSD Test       (garrying/GSD, 813 images)        - general real-world glass surfaces
  2. RGBD-GSD Test  (garrying/RGBD-GSD, 609 images)   - RGB-D glass surfaces + active depth-dropout rescue audit
  3. GSD-S Test     (garrying/GSD-S, 608 images)      - overlap check vs RGBD-GSD + 43-class non-glass FP attribution
  4. Trans10K-v2 Test (rdyzakya/Trans10K-v2, 4,428)   - stratified by architectural obstacles (`door`, `wall`, `window`,
                                                        `freezer`, `shelf`) vs handheld `things` (`cup`, `bottle`, etc.)

Protocol details:
  - Uses exact deployed Pure-RGB input contract: 4:3 center-crop -> 384x288 RGB + ImageNet normalization.
  - Because static public glass benchmarks do not provide camera intrinsics or IMU, v4.1 uses neutral upright
    gravity g_cam = [0, 1, 0] and 60-deg HFOV pinhole K (fx=fy=332.55, cx=192, cy=144). Crucially, G2 depends
    ONLY on frozen ConvNeXt RGB encoder features (`feat_s16`, `feat_s32`) and is 100% invariant to K and g_cam;
    v4.1 `normal_grav` verticality gate (`|n_down| < 0.65`) is reported separately as an ablation.
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import math
import os
import shutil
import subprocess
import sys
import time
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
from PIL import Image

CODE_DIR = Path(__file__).resolve().parent
for _p in (str(CODE_DIR), str(CODE_DIR.parent), "/content/code"):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from egogeom_losses_and_physics import compute_gravity_aligned_ray_map  # noqa: E402
from egogeom_omni_v41_model import EgoGeomOmniV41Net, EgoGeomV41Config, batch_host_focal_from_K  # noqa: E402

WORK = Path("/content/work")
DATA_DIR = WORK / "public_glass_zeroshot_v0"
CKPT_DIR = WORK / "ckpt"
OUT_DIR = WORK / "out_public_glass_zs"
DRIVE_DATA = "gdrive:BlindAssist/datasets/public_glass_zeroshot_v0"
DRIVE_OUT = "gdrive:BlindAssist/runs/egogeom_cane_blind_band_probe/public_glass_zeroshot_v0"

H_IN, W_IN = 288, 384
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
HIST_BINS = 1001  # bin k represents p in [k/1000, (k+1)/1000)

GSDS_CLASSES = [
    "unknown", "wall", "glass", "floor", "ceiling", "door", "chair", "table", "sofa",
    "cabinet", "curtain", "blinds", "bedding", "picture", "light", "clothes", "counter",
    "sink", "toilet", "towel", "mirror", "tv", "building_structure", "stationery", "plant",
    "person", "fridge", "bath_shower", "seat", "floor_mat", "fence", "ground", "bottle",
    "kitchenware", "road", "transport", "electronics", "food", "bag", "nature", "animal",
    "road_infrastructure", "clock",
]

# Official Trans10K-v2 RGB color mapping (from rdyzakya/Trans10K-v2 README)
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
        p4 = F.interpolate(self.lat4(f4), size=(18, 24), mode="bilinear", align_corners=False)
        return torch.sigmoid(self.fuse(torch.cat([p3, p4], dim=1)))


def corridor_mask_s16() -> np.ndarray:
    m = np.zeros((18, 24), dtype=bool)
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


def stage_assets() -> tuple[Path, Path]:
    t0 = time.time()
    ensure_deps()
    for d in (DATA_DIR, CKPT_DIR, OUT_DIR):
        d.mkdir(parents=True, exist_ok=True)

    v41_p = CKPT_DIR / "egogeom_omni_v41_pure_rgb_best.pt"
    if not v41_p.exists():
        print("[stage] Pulling v4.1 pure-RGB checkpoint from Drive...", flush=True)
        rclone_copy("gdrive:BlindAssist/runs/egogeom_omni_v41/egogeom_omni_v41_pure_rgb_best.pt", CKPT_DIR)

    g2_p = CKPT_DIR / "v41_frozen_glass_head_g2.pt"
    if not g2_p.exists():
        print("[stage] Pulling G2 glass head checkpoint from Drive...", flush=True)
        rclone_copy("gdrive:BlindAssist/runs/egogeom_cane_blind_band_probe/h12_v0/v41_frozen_glass_head_g2.pt", CKPT_DIR)

    needed = {
        "gsd": ("garrying/GSD", "data/test-00000-of-00001.parquet"),
        "rgbd_gsd": ("garrying/RGBD-GSD", "data/test-00000-of-00001.parquet"),
        "gsd_s": ("garrying/GSD-S", "data/test-00000-of-00001.parquet"),
        "trans10k_v2": ("rdyzakya/Trans10K-v2", "data/test-00000-of-00001.parquet"),
    }
    if not all((DATA_DIR / k / rp).exists() for k, (_, rp) in needed.items()):
        print("[stage] Pulling public glass test splits from Drive...", flush=True)
        rclone_copy(DRIVE_DATA, DATA_DIR)
    else:
        print("[stage] Reusing warm NVMe public glass test splits.", flush=True)

    # Fallback: if any parquet missed Drive upload, pull from HF and push to Drive
    from huggingface_hub import hf_hub_download
    for key, (repo, rel_p) in needed.items():
        lp = DATA_DIR / key / rel_p
        if not lp.exists():
            print(f"[stage] {key} missing on Drive, pulling from HF {repo}...", flush=True)
            (DATA_DIR / key).mkdir(parents=True, exist_ok=True)
            hf_hub_download(repo_id=repo, filename=rel_p, repo_type="dataset", local_dir=str(DATA_DIR / key))
            subprocess.run([
                "rclone", "copy", str(lp), f"{DRIVE_DATA}/{key}/data/", "--drive-chunk-size", "64M"
            ], check=True)

    print(f"[stage] Ready in {time.time() - t0:.1f}s", flush=True)
    return v41_p, g2_p


def decode_pil(cell) -> Image.Image:
    if isinstance(cell, dict) and cell.get("bytes") is not None:
        return Image.open(io.BytesIO(cell["bytes"]))
    if isinstance(cell, (bytes, bytearray)):
        return Image.open(io.BytesIO(cell))
    raise ValueError(f"Unsupported image cell type: {type(cell)}")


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


def preprocess_rgb_and_maps(
    rgb: np.ndarray, extra_maps: list[np.ndarray]
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    h, w = rgb.shape[:2]
    y0, x0, ch, cw = center_crop_43_coords(h, w)
    rgb_c = rgb[y0 : y0 + ch, x0 : x0 + cw]
    interp = cv2.INTER_AREA if W_IN < cw else cv2.INTER_LINEAR
    rgb_rs = cv2.resize(rgb_c, (W_IN, H_IN), interpolation=interp)
    rgb_n = ((rgb_rs.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1)
    out_maps = []
    for m in extra_maps:
        if m.shape[:2] != (h, w):
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
        mc = m[y0 : y0 + ch, x0 : x0 + cw]
        out_maps.append(cv2.resize(mc, (W_IN, H_IN), interpolation=cv2.INTER_NEAREST))
    return rgb_n, rgb_rs, out_maps


def img_fingerprint(rgb_rs: np.ndarray) -> str:
    gray = cv2.cvtColor(rgb_rs, cv2.COLOR_RGB2GRAY)
    small = cv2.resize(gray, (16, 12), interpolation=cv2.INTER_AREA)
    bits = (small >= np.median(small)).astype(np.uint8).tobytes()
    return hashlib.md5(bits).hexdigest()[:16]


class PixelMetricAccumulator:
    """Exact 1001-bin histogram accumulator for zero-RAM-overhead global ROC/PR/IoU/F1/BER."""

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
            p = p[v]
            m = m[v]
        if p.size == 0:
            return
        idx = np.clip((p * 1000.0 + 0.5).astype(np.int32), 0, 1000)
        p_pos = idx[m]
        p_neg = idx[~m]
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
            return {"n_pos": int(self.n_pos), "n_neg": int(self.n_neg), "valid": False}
        # Cumulative counts for threshold >= k/1000
        tp_ge = np.cumsum(self.pos_hist[::-1])[::-1].astype(np.float64)
        fp_ge = np.cumsum(self.neg_hist[::-1])[::-1].astype(np.float64)
        tpr = tp_ge / float(self.n_pos)
        fpr = fp_ge / float(self.n_neg)
        # ROC-AUC via trapezoid along increasing FPR
        order_fpr = fpr[::-1]
        order_tpr = tpr[::-1]
        auroc = float(np.trapezoid(order_tpr, order_fpr))
        # AP via precision-recall steps (descending threshold)
        denom = tp_ge + fp_ge
        prec = np.where(denom > 0, tp_ge / np.maximum(denom, 1.0), 1.0)
        # Standard step AP over recall increments
        rec = tpr[::-1]  # ascending recall from high thr -> low thr
        pre_asc = prec[::-1]
        ap = float(np.sum((rec[1:] - rec[:-1]) * pre_asc[1:]) + rec[0] * pre_asc[0])

        def at_thr(thr_idx: int) -> dict:
            tp = float(tp_ge[thr_idx])
            fp = float(fp_ge[thr_idx])
            fn = float(self.n_pos) - tp
            tn = float(self.n_neg) - fp
            iou = tp / max(tp + fp + fn, 1.0)
            pr = tp / max(tp + fp, 1.0)
            rc = tp / max(tp + fn, 1.0)
            f1 = 2.0 * pr * rc / max(pr + rc, 1e-12)
            # Official glass detection F_beta with beta^2 = 0.3
            fb03 = 1.3 * pr * rc / max(0.3 * pr + rc, 1e-12)
            fpr_v = fp / max(fp + tn, 1.0)
            fnr_v = fn / max(tp + fn, 1.0)
            ber = 100.0 * 0.5 * (fpr_v + fnr_v)
            return {
                "thr": round(thr_idx / 1000.0, 3),
                "iou": round(iou, 4),
                "f1": round(f1, 4),
                "f_beta03": round(fb03, 4),
                "precision": round(pr, 4),
                "recall": round(rc, 4),
                "fpr": round(fpr_v, 4),
                "ber_pct": round(ber, 2),
            }

        # Best IoU & Best F1 across thresholds 0.05..0.95
        sl = slice(50, 951)
        tp_s, fp_s = tp_ge[sl], fp_ge[sl]
        fn_s = float(self.n_pos) - tp_s
        iou_s = tp_s / np.maximum(tp_s + fp_s + fn_s, 1.0)
        f1_s = 2.0 * tp_s / np.maximum(2.0 * tp_s + fp_s + fn_s, 1.0)
        best_iou_k = int(50 + np.argmax(iou_s))
        best_f1_k = int(50 + np.argmax(f1_s))

        # Median prob for pos & neg
        pos_cdf = np.cumsum(self.pos_hist) / float(self.n_pos)
        neg_cdf = np.cumsum(self.neg_hist) / float(self.n_neg)
        med_pos = float(np.searchsorted(pos_cdf, 0.5)) / 1000.0
        med_neg = float(np.searchsorted(neg_cdf, 0.5)) / 1000.0

        return {
            "valid": True,
            "n_pos_px": int(self.n_pos),
            "n_neg_px": int(self.n_neg),
            "pos_frac": round(self.n_pos / float(tot), 4),
            "auroc": round(auroc, 4),
            "ap": round(ap, 4),
            "mae": round(self.abs_err_sum / float(tot), 4),
            "med_p_pos": round(med_pos, 4),
            "med_p_neg": round(med_neg, 4),
            "at_050": at_thr(500),
            "at_030": at_thr(300),
            "at_070": at_thr(700),
            "best_iou": at_thr(best_iou_k),
            "best_f1": at_thr(best_f1_k),
        }


def make_neutral_rays_and_focal(device: torch.device, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    fx = W_IN / (2.0 * math.tan(math.radians(30.0)))  # 60 deg HFOV
    K_np = np.array([[fx, 0.0, W_IN / 2.0], [0.0, fx, H_IN / 2.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    K_t = torch.from_numpy(K_np).to(device).unsqueeze(0).expand(batch_size, -1, -1).contiguous()
    g_t = torch.tensor([[0.0, 1.0, 0.0]], device=device, dtype=torch.float32).expand(batch_size, -1).contiguous()
    rays = compute_gravity_aligned_ray_map(K_t, g_t, H_IN, W_IN)
    hf = batch_host_focal_from_K(K_t, W_IN, H_IN)
    return rays, hf


def load_models(v41_p: Path, g2_p: Path, device: torch.device) -> tuple[EgoGeomOmniV41Net, FrozenDINOv3GlassHead]:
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
    return v41, g2


@torch.inference_mode()
def run_batch(
    v41: EgoGeomOmniV41Net,
    g2: FrozenDINOv3GlassHead,
    rgb_list: list[np.ndarray],
    rays_full: torch.Tensor,
    hf_full: torch.Tensor,
    device: torch.device,
    use_bf16: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    b = len(rgb_list)
    x = torch.from_numpy(np.stack(rgb_list, axis=0)).to(device, non_blocking=True)
    rays = rays_full[:b]
    hf = hf_full[:b]
    amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else contextlib.nullcontext()
    with amp_ctx:
        out = v41(x, rays, None, None, host_focal=hf, return_features=True)
        p_s16 = g2(out["feat_s16"], out["feat_s32"])  # [B, 1, 18, 24]
    p_s16_f = p_s16.float()
    p_full = F.interpolate(p_s16_f, size=(H_IN, W_IN), mode="bilinear", align_corners=False)[:, 0].cpu().numpy()
    p_s16_np = p_s16_f[:, 0].cpu().numpy()
    depth_np = out["depth_m"].float()[:, 0].cpu().numpy()
    # normal_grav channel 1 is n_down (+Y gravity down)
    ndown_s16 = F.interpolate(
        out["normal_grav"].float()[:, 1:2].abs(), size=(18, 24), mode="area"
    )[:, 0].cpu().numpy()
    log_sigma_np = out["log_sigma"].float()[:, 0].cpu().numpy()
    return p_full, p_s16_np, depth_np, ndown_s16, log_sigma_np


def eval_corridor_frame(
    gt_mask: np.ndarray, p_s16: np.ndarray, ndown_s16: np.ndarray, cmask: np.ndarray
) -> dict:
    gt_s16 = cv2.resize(gt_mask.astype(np.float32), (24, 18), interpolation=cv2.INTER_AREA)
    c_gt_frac = float((gt_s16[cmask] >= 0.5).mean())
    c_p50_raw = float((p_s16[cmask] >= 0.50).mean())
    c_p70_raw = float((p_s16[cmask] >= 0.70).mean())
    c_p30_raw = float((p_s16[cmask] >= 0.30).mean())
    vert = ndown_s16 < 0.65
    c_p50_vert = float(((p_s16 >= 0.50) & vert)[cmask].mean())
    c_p70_vert = float(((p_s16 >= 0.70) & vert)[cmask].mean())
    return {
        "c_gt_frac": c_gt_frac,
        "c_p30_raw": c_p30_raw,
        "c_p50_raw": c_p50_raw,
        "c_p70_raw": c_p70_raw,
        "c_p50_vert": c_p50_vert,
        "c_p70_vert": c_p70_vert,
        "c_mean_p": float(p_s16[cmask].mean()),
    }


def summarize_corridor(recs: list[dict]) -> dict:
    pos = [r for r in recs if r["c_gt_frac"] >= 0.10]
    neg = [r for r in recs if r["c_gt_frac"] == 0.0]
    def rate(lst, k, thr=0.10):
        return round(sum(1 for r in lst if r[k] >= thr) / len(lst), 4) if lst else None
    return {
        "n_frames_total": len(recs),
        "n_corridor_pos_ge10pct": len(pos),
        "n_corridor_neg_0pct": len(neg),
        "pos_recall_raw_p30_ge10": rate(pos, "c_p30_raw"),
        "pos_recall_raw_p50_ge10": rate(pos, "c_p50_raw"),
        "pos_recall_raw_p70_ge10": rate(pos, "c_p70_raw"),
        "pos_recall_vert_p50_ge10": rate(pos, "c_p50_vert"),
        "pos_recall_vert_p70_ge10": rate(pos, "c_p70_vert"),
        "neg_far_raw_p50_ge10": rate(neg, "c_p50_raw"),
        "neg_far_raw_p70_ge10": rate(neg, "c_p70_raw"),
        "neg_far_vert_p50_ge10": rate(neg, "c_p50_vert"),
        "neg_far_vert_p70_ge10": rate(neg, "c_p70_vert"),
    }


def eval_gsd_family(
    name: str,
    parquet_path: Path,
    v41: EgoGeomOmniV41Net,
    g2: FrozenDINOv3GlassHead,
    rays_full: torch.Tensor,
    hf_full: torch.Tensor,
    device: torch.device,
    use_bf16: bool,
    cmask: np.ndarray,
    batch_size: int = 32,
) -> tuple[dict, set[str], set[str], list[dict]]:
    t0 = time.time()
    pf = pq.ParquetFile(parquet_path)
    cols = [pf.schema_arrow.field(i).name for i in range(len(pf.schema_arrow))]
    has_depth = "depth" in cols
    has_seg = "seg" in cols
    want_cols = [c for c in ("image_id", "image", "mask", "depth", "seg") if c in cols]

    acc_all = PixelMetricAccumulator()
    acc_dropout_glass = PixelMetricAccumulator()  # pos=(glass & depth==0) vs neg=(non-glass & depth>0)
    log_sigma_drop_pos: list[np.ndarray] = []
    log_sigma_valid_neg: list[np.ndarray] = []
    depth_stats = {"glass_px": 0, "glass_drop_px": 0, "nonglass_px": 0, "nonglass_drop_px": 0}
    # GSD-S 43-class semantic false-positive breakdown on mask==0
    seg_ng_total = np.zeros(len(GSDS_CLASSES), dtype=np.int64)
    seg_ng_fp50 = np.zeros(len(GSDS_CLASSES), dtype=np.int64)
    seg_ng_fp70 = np.zeros(len(GSDS_CLASSES), dtype=np.int64)
    seg_ng_psum = np.zeros(len(GSDS_CLASSES), dtype=np.float64)

    ids_set: set[str] = set()
    fprints: set[str] = set()
    corr_recs: list[dict] = []
    sample_bank: list[dict] = []
    n_total = 0
    n_with_glass = 0

    for batch_tbl in pf.iter_batches(batch_size=batch_size, columns=want_cols):
        d = batch_tbl.to_pydict()
        m_len = len(d["image"])
        rgb_n_list, rgb_rs_list, mask_list, depth_list, seg_list, id_list = [], [], [], [], [], []
        for i in range(m_len):
            img_id = str(d["image_id"][i]) if "image_id" in d else f"{n_total + i:06d}"
            ids_set.add(img_id)
            rgb = np.array(decode_pil(d["image"][i]).convert("RGB"))
            msk = np.array(decode_pil(d["mask"][i]).convert("L"))
            extras = [msk]
            if has_depth:
                extras.append(np.array(decode_pil(d["depth"][i])))
            if has_seg:
                extras.append(np.array(decode_pil(d["seg"][i]).convert("L")))
            rgb_n, rgb_rs, out_m = preprocess_rgb_and_maps(rgb, extras)
            rgb_n_list.append(rgb_n)
            rgb_rs_list.append(rgb_rs)
            mask_list.append(out_m[0] >= 128)
            idx_e = 1
            if has_depth:
                depth_list.append(out_m[idx_e])
                idx_e += 1
            if has_seg:
                seg_list.append(out_m[idx_e])
            id_list.append(img_id)
            fprints.add(img_fingerprint(rgb_rs))

        p_full, p_s16, depth_pred, ndown_s16, log_sigma = run_batch(
            v41, g2, rgb_n_list, rays_full, hf_full, device, use_bf16
        )

        for i in range(m_len):
            n_total += 1
            gm = mask_list[i]
            pf_i = p_full[i]
            if int(gm.sum()) >= 10:
                n_with_glass += 1
            acc_all.update(pf_i, gm)
            crec = eval_corridor_frame(gm, p_s16[i], ndown_s16[i], cmask)
            corr_recs.append(crec)

            # Frame-level IoU & FP rate for contact-sheet selection
            pred50 = pf_i >= 0.50
            tp_i = int((pred50 & gm).sum())
            fp_i = int((pred50 & (~gm)).sum())
            fn_i = int(((~pred50) & gm).sum())
            iou_i = tp_i / max(tp_i + fp_i + fn_i, 1)
            rec_i = tp_i / max(tp_i + fn_i, 1)
            ng_fp_rate = fp_i / max(int((~gm).sum()), 1)

            if has_depth:
                dm = depth_list[i]
                is_drop = dm == 0
                g_drop = gm & is_drop
                ng_valid = (~gm) & (~is_drop)
                depth_stats["glass_px"] += int(gm.sum())
                depth_stats["glass_drop_px"] += int(g_drop.sum())
                depth_stats["nonglass_px"] += int((~gm).sum())
                depth_stats["nonglass_drop_px"] += int(((~gm) & is_drop).sum())
                valid_pair = g_drop | ng_valid
                acc_dropout_glass.update(pf_i, g_drop, valid_pair)
                # Subsample 1/16 for log_sigma AUROC comparison
                ls_sub = log_sigma[i][::4, ::4]
                gd_sub = g_drop[::4, ::4]
                nv_sub = ng_valid[::4, ::4]
                if gd_sub.any():
                    log_sigma_drop_pos.append(ls_sub[gd_sub])
                if nv_sub.any():
                    log_sigma_valid_neg.append(ls_sub[nv_sub])

            top_fp_cls = ""
            if has_seg:
                sg = np.clip(seg_list[i], 0, len(GSDS_CLASSES) - 1)
                ng = ~gm
                sg_ng = sg[ng]
                pf_ng = pf_i[ng]
                if sg_ng.size:
                    seg_ng_total += np.bincount(sg_ng, minlength=len(GSDS_CLASSES))
                    fp50_m = pf_ng >= 0.50
                    if fp50_m.any():
                        cnt50 = np.bincount(sg_ng[fp50_m], minlength=len(GSDS_CLASSES))
                        seg_ng_fp50 += cnt50
                        top_c = int(np.argmax(cnt50))
                        top_fp_cls = GSDS_CLASSES[top_c]
                    fp70_m = pf_ng >= 0.70
                    if fp70_m.any():
                        seg_ng_fp70 += np.bincount(sg_ng[fp70_m], minlength=len(GSDS_CLASSES))
                    seg_ng_psum += np.bincount(sg_ng, weights=pf_ng, minlength=len(GSDS_CLASSES))

            # Store lightweight candidate metadata (keep images only for strong candidates in bounded pool)
            sample_bank.append({
                "dataset": name,
                "id": id_list[i],
                "c_gt_frac": crec["c_gt_frac"],
                "c_p50_raw": crec["c_p50_raw"],
                "iou": iou_i,
                "rec": rec_i,
                "ng_fp_rate": ng_fp_rate,
                "glass_frac": float(gm.mean()),
                "top_fp_cls": top_fp_cls,
                "rgb": rgb_rs_list[i],
                "gt": gm,
                "p_full": (pf_i * 255).astype(np.uint8),
                "depth_pred": depth_pred[i].astype(np.float16),
                "sensor_drop": (depth_list[i] == 0) if has_depth else None,
            })

    # Keep only top-12 hits, top-12 misses, and top-12 FPs in memory to stay lean
    c_pos = [s for s in sample_bank if s["c_gt_frac"] >= 0.15]
    hits = sorted(c_pos, key=lambda x: (-x["iou"], -x["c_gt_frac"]))[:8]
    misses = sorted(c_pos, key=lambda x: (x["c_p50_raw"], x["rec"], -x["c_gt_frac"]))[:8]
    fps = sorted([s for s in sample_bank if s["glass_frac"] < 0.50], key=lambda x: -x["ng_fp_rate"])[:10]
    kept = []
    seen_ids = set()
    for grp, lst in (("hit", hits), ("miss", misses), ("fp", fps)):
        for s in lst:
            k = (grp, s["id"])
            if k not in seen_ids:
                s2 = dict(s)
                s2["group"] = grp
                kept.append(s2)
                seen_ids.add(k)

    report = {
        "dataset": name,
        "n_total": n_total,
        "n_with_glass_ge10px": n_with_glass,
        "elapsed_s": round(time.time() - t0, 2),
        "pixel_metrics": acc_all.summarize(),
        "corridor_metrics": summarize_corridor(corr_recs),
    }

    if has_depth:
        from sklearn.metrics import roc_auc_score
        ls_auc = None
        if log_sigma_drop_pos and log_sigma_valid_neg:
            lp = np.concatenate(log_sigma_drop_pos)
            ln = np.concatenate(log_sigma_valid_neg)
            # subsample to max 200k each for speed
            rng = np.random.default_rng(42)
            if lp.size > 200000:
                lp = rng.choice(lp, 200000, replace=False)
            if ln.size > 200000:
                ln = rng.choice(ln, 200000, replace=False)
            y = np.concatenate([np.ones(lp.size), np.zeros(ln.size)])
            s = np.concatenate([lp, ln])
            ls_auc = round(float(roc_auc_score(y, s)), 4)
        report["rgbd_sensor_dropout_audit"] = {
            "glass_sensor_dropout_rate": round(depth_stats["glass_drop_px"] / max(depth_stats["glass_px"], 1), 4),
            "nonglass_sensor_dropout_rate": round(depth_stats["nonglass_drop_px"] / max(depth_stats["nonglass_px"], 1), 4),
            "g2_on_dropout_glass_vs_valid_nonglass": acc_dropout_glass.summarize(),
            "v41_log_sigma_auroc_dropout_glass_vs_valid_nonglass": ls_auc,
        }

    if has_seg:
        cls_rows = []
        tot_fp50 = max(int(seg_ng_fp50.sum()), 1)
        for ci, cname in enumerate(GSDS_CLASSES):
            cnt = int(seg_ng_total[ci])
            if cnt == 0:
                continue
            fp50 = int(seg_ng_fp50[ci])
            fp70 = int(seg_ng_fp70[ci])
            cls_rows.append({
                "class_id": ci,
                "class_name": cname,
                "nonglass_px": cnt,
                "fp50_px": fp50,
                "fp50_rate": round(fp50 / float(cnt), 4),
                "fp70_rate": round(fp70 / float(cnt), 4),
                "share_of_all_fp50": round(fp50 / float(tot_fp50), 4),
                "mean_p_glass": round(float(seg_ng_psum[ci]) / float(cnt), 4),
            })
        cls_rows.sort(key=lambda r: -r["fp50_px"])
        report["gsds_nonglass_fp_semantic_top15"] = cls_rows[:15]
        cls_by_rate = sorted([r for r in cls_rows if r["nonglass_px"] >= 50000], key=lambda r: -r["fp50_rate"])
        report["gsds_nonglass_fp_by_rate_top15"] = cls_by_rate[:15]

    print(
        f"[{name}] n={n_total} ({n_with_glass} w/ glass) | "
        f"AUROC={report['pixel_metrics']['auroc']} AP={report['pixel_metrics']['ap']} "
        f"IoU@0.5={report['pixel_metrics']['at_050']['iou']} F1@0.5={report['pixel_metrics']['at_050']['f1']} "
        f"BER={report['pixel_metrics']['at_050']['ber_pct']}% | "
        f"CorrRec@p50={report['corridor_metrics']['pos_recall_raw_p50_ge10']} "
        f"({report['elapsed_s']}s)",
        flush=True,
    )
    return report, ids_set, fprints, kept


def decode_trans10k_class_map(mask_rgba: np.ndarray) -> np.ndarray:
    """Map Trans10K-v2 RGB palette to class index 0..11 (exact match, plus 1-image red cup fix)."""
    rgb = mask_rgba[..., :3]
    out = np.zeros(rgb.shape[:2], dtype=np.uint8)
    # Fast packed 24-bit integer comparison
    packed = (rgb[..., 0].astype(np.int32) << 16) | (rgb[..., 1].astype(np.int32) << 8) | rgb[..., 2].astype(np.int32)
    for idx, cname in enumerate(TRANS10K_CLASS_LIST):
        if idx == 0:
            continue
        r, g, b = TRANS10K_CLASSES[cname]
        code = (r << 16) | (g << 8) | b
        out[packed == code] = idx
    # Official README note: 1 cup image encoded as pure red (255, 0, 0)
    out[packed == (255 << 16)] = TRANS10K_CLASS_LIST.index("cup")
    return out


def eval_trans10k(
    parquet_path: Path,
    v41: EgoGeomOmniV41Net,
    g2: FrozenDINOv3GlassHead,
    rays_full: torch.Tensor,
    hf_full: torch.Tensor,
    device: torch.device,
    use_bf16: bool,
    cmask: np.ndarray,
    batch_size: int = 32,
) -> tuple[dict, set[str], list[dict]]:
    t0 = time.time()
    pf = pq.ParquetFile(parquet_path)

    acc_all = PixelMetricAccumulator()
    acc_stuff = PixelMetricAccumulator()   # architectural obstacles vs background (exclude things)
    acc_things = PixelMetricAccumulator()  # handheld glassware vs background (exclude stuff)
    per_cls_acc = {c: PixelMetricAccumulator() for c in TRANS10K_CLASS_LIST if c != "background"}
    per_cls_img_cnt = {c: 0 for c in TRANS10K_CLASS_LIST if c != "background"}
    per_cls_corr_recs: dict[str, list[dict]] = {c: [] for c in ("all_glass", "stuff_arch", "door", "wall", "window", "freezer", "shelf", "things_small")}

    stuff_ids = [TRANS10K_CLASS_LIST.index(c) for c in TRANS10K_STUFF]
    things_ids = [TRANS10K_CLASS_LIST.index(c) for c in TRANS10K_THINGS]
    door_id = TRANS10K_CLASS_LIST.index("door")
    wall_id = TRANS10K_CLASS_LIST.index("wall")

    fprints: set[str] = set()
    door_wall_hits: list[dict] = []
    door_wall_misses: list[dict] = []
    n_total = 0

    for batch_tbl in pf.iter_batches(batch_size=batch_size, columns=["image", "mask"]):
        d = batch_tbl.to_pydict()
        m_len = len(d["image"])
        rgb_n_list, rgb_rs_list, cls_list = [], [], []
        for i in range(m_len):
            rgb = np.array(decode_pil(d["image"][i]).convert("RGB"))
            msk_rgba = np.array(decode_pil(d["mask"][i]).convert("RGBA"))
            cls_map = decode_trans10k_class_map(msk_rgba)
            rgb_n, rgb_rs, out_m = preprocess_rgb_and_maps(rgb, [cls_map])
            rgb_n_list.append(rgb_n)
            rgb_rs_list.append(rgb_rs)
            cls_list.append(out_m[0])
            fprints.add(img_fingerprint(rgb_rs))

        p_full, p_s16, depth_pred, ndown_s16, _ = run_batch(
            v41, g2, rgb_n_list, rays_full, hf_full, device, use_bf16
        )

        for i in range(m_len):
            idx_global = n_total
            n_total += 1
            cm = cls_list[i]
            pf_i = p_full[i]
            bg = cm == 0
            any_g = cm > 0
            is_stuff = np.isin(cm, stuff_ids)
            is_things = np.isin(cm, things_ids)

            acc_all.update(pf_i, any_g)
            # On frames that have stuff (or pure background), evaluate stuff vs bg
            if is_stuff.any():
                acc_stuff.update(pf_i, is_stuff, is_stuff | bg)
            if is_things.any():
                acc_things.update(pf_i, is_things, is_things | bg)

            per_cls_corr_recs["all_glass"].append(eval_corridor_frame(any_g, p_s16[i], ndown_s16[i], cmask))
            if is_stuff.any():
                per_cls_corr_recs["stuff_arch"].append(eval_corridor_frame(is_stuff, p_s16[i], ndown_s16[i], cmask))
            if is_things.any() and not is_stuff.any():
                per_cls_corr_recs["things_small"].append(eval_corridor_frame(is_things, p_s16[i], ndown_s16[i], cmask))

            present = np.unique(cm)
            for cid in present:
                if cid == 0:
                    continue
                cname = TRANS10K_CLASS_LIST[int(cid)]
                c_mask = cm == cid
                if int(c_mask.sum()) >= 10:
                    per_cls_img_cnt[cname] += 1
                    per_cls_acc[cname].update(pf_i, c_mask, c_mask | bg)
                    if cname in per_cls_corr_recs:
                        per_cls_corr_recs[cname].append(eval_corridor_frame(c_mask, p_s16[i], ndown_s16[i], cmask))

            # Collect visual candidates specifically for navigation-critical door / wall!
            is_dw = (cm == door_id) | (cm == wall_id)
            if is_dw.any():
                crec = eval_corridor_frame(is_dw, p_s16[i], ndown_s16[i], cmask)
                if crec["c_gt_frac"] >= 0.15:
                    pred50 = pf_i >= 0.50
                    tp_i = int((pred50 & is_dw).sum())
                    fp_i = int((pred50 & bg).sum())
                    fn_i = int(((~pred50) & is_dw).sum())
                    iou_i = tp_i / max(tp_i + fp_i + fn_i, 1)
                    rec_i = tp_i / max(tp_i + fn_i, 1)
                    lbl = "door+wall" if ((cm == door_id).any() and (cm == wall_id).any()) else ("door" if (cm == door_id).any() else "wall")
                    entry = {
                        "dataset": f"trans10k_{lbl}",
                        "id": f"t10k_{idx_global:04d}",
                        "c_gt_frac": crec["c_gt_frac"],
                        "c_p50_raw": crec["c_p50_raw"],
                        "iou": iou_i,
                        "rec": rec_i,
                        "rgb": rgb_rs_list[i],
                        "gt": is_dw,
                        "p_full": (pf_i * 255).astype(np.uint8),
                        "depth_pred": depth_pred[i].astype(np.float16),
                    }
                    # Maintain bounded top-8 hits & misses
                    if len(door_wall_hits) < 8 or iou_i > door_wall_hits[-1]["iou"]:
                        door_wall_hits.append(entry)
                        door_wall_hits.sort(key=lambda x: (-x["iou"], -x["c_gt_frac"]))
                        door_wall_hits = door_wall_hits[:8]
                    if len(door_wall_misses) < 8 or (crec["c_p50_raw"], rec_i) < (door_wall_misses[-1]["c_p50_raw"], door_wall_misses[-1]["rec"]):
                        door_wall_misses.append(entry)
                        door_wall_misses.sort(key=lambda x: (x["c_p50_raw"], x["rec"], -x["c_gt_frac"]))
                        door_wall_misses = door_wall_misses[:8]

        if n_total % 1024 == 0 or n_total == pf.metadata.num_rows:
            print(f"[trans10k_v2] processed {n_total}/{pf.metadata.num_rows} ({time.time() - t0:.1f}s)...", flush=True)

    report = {
        "dataset": "trans10k_v2_test",
        "n_total": n_total,
        "elapsed_s": round(time.time() - t0, 2),
        "all_transparent_pixel": acc_all.summarize(),
        "stuff_architectural_pixel": acc_stuff.summarize(),
        "things_handheld_pixel": acc_things.summarize(),
        "per_class_pixel": {
            c: {"n_images_ge10px": per_cls_img_cnt[c], **per_cls_acc[c].summarize()}
            for c in TRANS10K_CLASS_LIST if c != "background"
        },
        "corridor_metrics": {k: summarize_corridor(v) for k, v in per_cls_corr_recs.items()},
    }
    print(
        f"[trans10k_v2] DONE n={n_total} | "
        f"Stuff(Arch) AUROC={report['stuff_architectural_pixel']['auroc']} IoU@0.5={report['stuff_architectural_pixel']['at_050']['iou']} "
        f"Door IoU@0.5={report['per_class_pixel']['door']['at_050']['iou']} Rec@0.5={report['per_class_pixel']['door']['at_050']['recall']} | "
        f"Wall IoU@0.5={report['per_class_pixel']['wall']['at_050']['iou']} Rec@0.5={report['per_class_pixel']['wall']['at_050']['recall']} | "
        f"Things IoU@0.5={report['things_handheld_pixel']['at_050']['iou']} ({report['elapsed_s']}s)",
        flush=True,
    )
    kept = []
    for s in door_wall_hits[:6]:
        s2 = dict(s); s2["group"] = "hit"; kept.append(s2)
    for s in door_wall_misses[:6]:
        s2 = dict(s); s2["group"] = "miss"; kept.append(s2)
    return report, fprints, kept


def overlay_mask(rgb: np.ndarray, mask: np.ndarray, color=(0, 255, 80), alpha=0.45) -> np.ndarray:
    out = rgb.astype(np.float32).copy()
    m = mask.astype(bool)
    out[m] = out[m] * (1.0 - alpha) + np.array(color, dtype=np.float32) * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def save_contact_sheet(items: list[dict], out_path: Path, title: str, show_sensor_drop: bool = False) -> None:
    if not items:
        return
    n = len(items)
    ncols = 4 if show_sensor_drop else 3
    fig, axes = plt.subplots(n, ncols, figsize=(ncols * 3.8, n * 2.3), dpi=130)
    if n == 1:
        axes = axes[None, :]
    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.995)
    for r, it in enumerate(items):
        rgb = it["rgb"]
        gt_ov = overlay_mask(rgb, it["gt"], color=(0, 255, 100), alpha=0.45)
        prob = it["p_full"].astype(np.float32) / 255.0
        tag = f"[{it.get('group','').upper()}] {it['dataset']} #{it['id']}"
        meta = f"IoU={it['iou']:.2f} Rec={it['rec']:.2f} CorrGT={it['c_gt_frac']:.0%} CorrP50={it['c_p50_raw']:.0%}"
        if it.get("top_fp_cls"):
            meta += f" FP:{it['top_fp_cls']}({it.get('ng_fp_rate',0):.0%})"

        axes[r, 0].imshow(gt_ov)
        axes[r, 0].set_title(f"{tag}\nRGB + GT Glass (green)", fontsize=8)
        axes[r, 1].imshow(prob, cmap="inferno", vmin=0.0, vmax=1.0)
        axes[r, 1].set_title(f"G2 p_glass (0..1)\n{meta}", fontsize=8)
        dep = it["depth_pred"].astype(np.float32)
        axes[r, 2].imshow(np.clip(dep, 0.3, 8.0), cmap="turbo_r", vmin=0.3, vmax=8.0)
        axes[r, 2].set_title("v4.1 Pure-RGB Depth (0.3-8m)", fontsize=8)
        if show_sensor_drop:
            sd = it.get("sensor_drop")
            if sd is not None:
                axes[r, 3].imshow(overlay_mask(rgb, sd, color=(255, 60, 60), alpha=0.55))
                axes[r, 3].set_title("Active RGB-D Dropout (red=0)", fontsize=8)
            else:
                axes[r, 3].axis("off")
        for c in range(ncols):
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])
    plt.tight_layout(rect=[0, 0, 1, 0.985])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[sheet] Saved {out_path.name} ({out_path.stat().st_size / 1e6:.2f} MB)", flush=True)


def main() -> None:
    t0 = time.time()
    v41_p, g2_p = stage_assets()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8
    print(f"[env] device={device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'}) bf16={use_bf16}", flush=True)

    v41, g2 = load_models(v41_p, g2_p, device)
    batch_size = 32
    rays_full, hf_full = make_neutral_rays_and_focal(device, batch_size)
    cmask = corridor_mask_s16()

    rep_gsd, ids_gsd, fp_gsd, kept_gsd = eval_gsd_family(
        "gsd_test", DATA_DIR / "gsd/data/test-00000-of-00001.parquet",
        v41, g2, rays_full, hf_full, device, use_bf16, cmask, batch_size
    )
    rep_rgbd, ids_rgbd, fp_rgbd, kept_rgbd = eval_gsd_family(
        "rgbd_gsd_test", DATA_DIR / "rgbd_gsd/data/test-00000-of-00001.parquet",
        v41, g2, rays_full, hf_full, device, use_bf16, cmask, batch_size
    )
    rep_gsds, ids_gsds, fp_gsds, kept_gsds = eval_gsd_family(
        "gsd_s_test", DATA_DIR / "gsd_s/data/test-00000-of-00001.parquet",
        v41, g2, rays_full, hf_full, device, use_bf16, cmask, batch_size
    )
    rep_t10k, fp_t10k, kept_t10k = eval_trans10k(
        DATA_DIR / "trans10k_v2/data/test-00000-of-00001.parquet",
        v41, g2, rays_full, hf_full, device, use_bf16, cmask, batch_size
    )

    overlap_audit = {
        "image_id_overlap": {
            "gsd_vs_rgbd_gsd": len(ids_gsd & ids_rgbd),
            "gsd_vs_gsd_s": len(ids_gsd & ids_gsds),
            "rgbd_gsd_vs_gsd_s": len(ids_rgbd & ids_gsds),
        },
        "perceptual_hash_overlap": {
            "gsd_vs_rgbd_gsd": len(fp_gsd & fp_rgbd),
            "gsd_vs_gsd_s": len(fp_gsd & fp_gsds),
            "rgbd_gsd_vs_gsd_s": len(fp_rgbd & fp_gsds),
            "gsd_vs_trans10k": len(fp_gsd & fp_t10k),
            "rgbd_gsd_vs_trans10k": len(fp_rgbd & fp_t10k),
            "gsd_s_vs_trans10k": len(fp_gsds & fp_t10k),
        },
    }
    print("[overlap]", json.dumps(overlap_audit, indent=2), flush=True)

    # Export forensic contact sheets
    save_contact_sheet(
        kept_t10k, OUT_DIR / "sheet_trans10k_doors_walls.png",
        "Zero-Shot G2 on Trans10K-v2 Architectural Glass Doors & Walls (Top-6 Hits & Top-6 Worst Misses)",
        show_sensor_drop=False,
    )
    gsd_rgbd_vis = (
        [x for x in kept_gsd if x["group"] == "hit"][:3]
        + [x for x in kept_gsd if x["group"] == "miss"][:3]
        + [x for x in kept_rgbd if x["group"] == "hit"][:3]
        + [x for x in kept_rgbd if x["group"] == "miss"][:3]
    )
    save_contact_sheet(
        gsd_rgbd_vis, OUT_DIR / "sheet_gsd_rgbd_gsd.png",
        "Zero-Shot G2 on GSD & RGBD-GSD Test (Top Hits & Worst Misses + Active RGB-D Depth Dropout)",
        show_sensor_drop=True,
    )
    save_contact_sheet(
        [x for x in kept_gsds if x["group"] == "fp"][:8], OUT_DIR / "sheet_gsds_false_positives.png",
        "Zero-Shot G2 Worst Non-Glass False Positives on GSD-S Test (with 43-Class Semantic Attribution)",
        show_sensor_drop=False,
    )

    summary = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "protocol": {
            "weights": ["egogeom_omni_v41_pure_rgb_best.pt", "v41_frozen_glass_head_g2.pt"],
            "input_hw": [H_IN, W_IN],
            "crop_mode": "4:3 center-crop + isotropic resize (deployed contract)",
            "g2_k_gravity_invariant": True,
            "v41_neutral_assumptions": "g_cam=[0,1,0], 60deg HFOV pinhole (only affects v4.1 depth/normal_grav)",
            "corridor_mask_s16": "rows 4..14, cols 6..18 on 18x24",
            "verticality_gate": "|n_down| < 0.65",
        },
        "total_elapsed_s": round(time.time() - t0, 2),
        "overlap_audit": overlap_audit,
        "datasets": {
            "gsd_test": rep_gsd,
            "rgbd_gsd_test": rep_rgbd,
            "gsd_s_test": rep_gsds,
            "trans10k_v2_test": rep_t10k,
        },
    }
    rep_path = OUT_DIR / "public_glass_zeroshot_report.json"
    rep_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"[rclone] Uploading results to {DRIVE_OUT}...", flush=True)
    subprocess.run(["rclone", "copy", str(OUT_DIR), DRIVE_OUT, "--transfers", "8", "-v"], check=True)
    subprocess.run(["rclone", "ls", DRIVE_OUT], check=True)
    print(f"[ALL DONE] Total elapsed: {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
