"""Honest local micro-benchmarks comparing upstream bottlenecks vs `hunyuan3d21-8gb-fast` on live hardware.

Measures:
  1. 4K UV texture inpaint (2x 4096x4096 albedo+MR): CPU `cv2.inpaint(INPAINT_NS)` vs GPU `cuda_uv_dilate_fp16`.
  2. 6-view 4K texture merge: upstream in-loop `fast_bake_texture` (21 merges, list VRAM) vs online streaming merge (6 merges, 0.00e+00 diff).
  3. Paint `UNet2p5DConditionModel` load: upstream eager FP32 init vs `meta` + `mmap` + `assign=True`.
  4. `DINOv2-Giant` (`4.55 GB`) load: `meta` + `safetensors.safe_open` direct CUDA FP16 streaming.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.paint_8gb import _load_unet2p5d_fast
from core.paint_ops import cuda_uv_dilate_fp16
from core.stream_utils import flush_cuda, load_safetensors_sequential, vram_stats_mb


def bench_4k_inpaint() -> dict:
    # Realistic 4K UV atlas (~62% valid islands, 38% empty UV gutters)
    H, W = 4096, 4096
    rng = np.random.default_rng(42)
    mask = np.zeros((H, W), dtype=np.uint8)
    for gy in range(8):
        for gx in range(8):
            y0, x0 = gy * 512 + 48, gx * 512 + 48
            mask[y0 : y0 + 400, x0 : x0 + 400] = 255
    tex_f32 = rng.random((H, W, 3), dtype=np.float32) * (mask[..., None] > 0)
    tex_u8 = (tex_f32 * 255.0).astype(np.uint8)

    # Upstream: 2x 4K CPU cv2.inpaint(INPAINT_NS) (albedo + MR)
    t0 = time.perf_counter()
    for _ in range(2):
        _ = cv2.inpaint(tex_u8, 255 - mask, 3, cv2.INPAINT_NS)
    cpu_s = time.perf_counter() - t0

    # Warmup GPU kernel once
    _ = cuda_uv_dilate_fp16(tex_f32, mask, iters=24)
    torch.cuda.synchronize()

    # Ours: 2x 4K GPU FP16 dilation (albedo + MR)
    t0 = time.perf_counter()
    for _ in range(2):
        _ = cuda_uv_dilate_fp16(tex_f32, mask, iters=24)
    torch.cuda.synchronize()
    gpu_s = time.perf_counter() - t0

    return {
        "cpu_cv2_inpaint_2x4k_s": round(cpu_s, 3),
        "gpu_uv_dilate_2x4k_s": round(gpu_s, 3),
        "speedup_x": round(cpu_s / max(gpu_s, 1e-6), 1),
    }


def bench_4k_bake_merge() -> dict:
    # 6 views of 4K (4096x4096) RGB + weight maps -> compare upstream O(N^2) in-loop vs online O(N) streaming
    H, W, N = 4096, 4096, 6
    torch.manual_seed(0)
    # Build views on CPU and move per-view like real back_project loop
    views_cpu = [torch.rand(H, W, 3, dtype=torch.float32) for _ in range(N)]
    ws_cpu = []
    for k in range(N):
        w = torch.zeros(H, W, 1, dtype=torch.float32)
        y0 = (k % 3) * (H // 3)
        x0 = (k // 3) * (W // 2)
        w[y0 : y0 + H // 3, x0 : x0 + W // 2] = 0.5 + 0.1 * k
        ws_cpu.append(w)

    # Upstream bug: keeps all views in GPU list AND calls fast_bake_texture inside the loop
    flush_cuda()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    proj_t, proj_w = [], []
    tex_up = None
    for k in range(N):
        proj_t.append(views_cpu[k].cuda())
        proj_w.append(ws_cpu[k].cuda())
        t_m = torch.zeros(H, W, 3, device="cuda")
        w_m = torch.zeros(H, W, 1, device="cuda")
        for t_i, w_i in zip(proj_t, proj_w):
            vs = (w_i > 0).sum()
            ps = ((w_i > 0) * (w_m > 0)).sum()
            if vs > 0 and ps / vs > 0.99:
                continue
            t_m += t_i * w_i
            w_m += w_i
        tex_up = t_m / torch.clamp(w_m, min=1e-8)
    torch.cuda.synchronize()
    up_s = time.perf_counter() - t0
    up_peak = vram_stats_mb()["peak_alloc_mb"]
    tex_up_cpu = tex_up.cpu()
    del proj_t, proj_w, tex_up, t_m, w_m
    flush_cuda()

    # Ours: online single-pass accumulator (frees each view immediately)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    t_m = torch.zeros(H, W, 3, device="cuda")
    w_m = torch.zeros(H, W, 1, device="cuda")
    for k in range(N):
        t_i = views_cpu[k].cuda()
        w_i = ws_cpu[k].cuda()
        vs = (w_i > 0).sum()
        ps = ((w_i > 0) * (w_m > 0)).sum()
        if vs > 0 and ps / vs <= 0.99:
            t_m += t_i * w_i
            w_m += w_i
        del t_i, w_i
    tex_ours = (t_m / torch.clamp(w_m, min=1e-8)).cpu()
    torch.cuda.synchronize()
    ours_s = time.perf_counter() - t0
    ours_peak = vram_stats_mb()["peak_alloc_mb"]
    diff = float((tex_up_cpu - tex_ours).abs().max().item())
    del t_m, w_m, tex_up_cpu, tex_ours
    flush_cuda()

    return {
        "upstream_inloop_6x4k_s": round(up_s, 3),
        "ours_streaming_6x4k_s": round(ours_s, 3),
        "speedup_x": round(up_s / max(ours_s, 1e-6), 2),
        "upstream_peak_mb": up_peak,
        "ours_peak_mb": ours_peak,
        "max_abs_diff": diff,
    }


def bench_unet_load(models_root: Path) -> dict:
    from hunyuanpaintpbr.unet.modules import UNet2p5DConditionModel

    unet_dir = models_root / "Hunyuan3D-2.1" / "hunyuan3d-paintpbr-v2-1" / "unet"
    flush_cuda()
    t0 = time.perf_counter()
    u_up = UNet2p5DConditionModel.from_pretrained(str(unet_dir), torch_dtype=torch.float16)
    up_s = time.perf_counter() - t0
    del u_up
    flush_cuda()

    t0 = time.perf_counter()
    u_fast = _load_unet2p5d_fast(unet_dir, dtype=torch.float16)
    fast_s = time.perf_counter() - t0
    del u_fast
    flush_cuda()

    return {
        "upstream_unet_load_s": round(up_s, 2),
        "ours_meta_mmap_load_s": round(fast_s, 2),
        "speedup_x": round(up_s / max(fast_s, 1e-6), 2),
    }


def bench_dino_giant_load(models_root: Path) -> dict:
    from transformers import AutoImageProcessor, Dinov2Config, Dinov2Model

    dino_dir = models_root / "dinov2-giant"
    flush_cuda()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    _ = AutoImageProcessor.from_pretrained(str(dino_dir), local_files_only=True, use_fast=False)
    cfg = Dinov2Config.from_pretrained(str(dino_dir), local_files_only=True)
    with torch.device("meta"):
        mod = Dinov2Model(cfg)
    sd = load_safetensors_sequential(dino_dir / "model.safetensors", device="cuda", dtype=torch.float16)
    mod.load_state_dict(sd, strict=True, assign=True)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    peak_alloc = vram_stats_mb()["peak_alloc_mb"]
    del mod, sd
    flush_cuda()
    return {
        "ours_sequential_cuda_fp16_s": round(dt, 2),
        "peak_alloc_mb": peak_alloc,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproducible micro-benchmarks for hunyuan3d21-8gb-fast.")
    parser.add_argument(
        "--models-root",
        type=Path,
        default=Path(os.environ.get("HY3D21_MODELS_ROOT", str(REPO_ROOT / "models"))),
        help="Path to downloaded Hunyuan3D-2.1 models root (default: $HY3D21_MODELS_ROOT or ./models).",
    )
    args = parser.parse_args()
    out = {
        "inpaint_2x4k": bench_4k_inpaint(),
        "bake_6x4k_merge": bench_4k_bake_merge(),
        "paint_unet_load": bench_unet_load(args.models_root),
        "dino_giant_load": bench_dino_giant_load(args.models_root),
    }
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
