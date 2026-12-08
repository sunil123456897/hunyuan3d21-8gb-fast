"""CLI for `hunyuan3d21-8gb-fast`: Bit-Exact (0.00e+00) Lossless 8 GB VRAM Hunyuan3D-2.1 Runner.

Supports:
  - Full Image-to-PBR-3D (`--image ... --out-dir ...`)
  - Shape-only generation (`--shape-only`)
  - Paint-only PBR texturing of any existing mesh (`--paint-only --mesh ... --image ...`)
  - Mathematical bit-exactness verification (`--verify-bit-exact`)
"""

from __future__ import annotations

import os
import sys

# Must be set before importing torch (expandable_segments is Linux-only)
if sys.platform != "win32":
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict

# CRITICAL on Windows: import torch BEFORE CUDA extensions (`nvdiffrast`)
import torch

from core.paint_8gb import LosslessPaintEngine
from core.shape_8gb import LosslessShapeEngine
from core.stream_utils import flush_cuda, vram_stats_mb

REPO_ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Bit-exact (0.00e+00) lossless 8 GB VRAM runner for Tencent Hunyuan3D-2.1 (Shape + PBR Paint)."
    )
    parser.add_argument(
        "--models-root",
        type=Path,
        default=Path(os.environ.get("HY3D21_MODELS_ROOT", str(REPO_ROOT / "models"))),
        help="Root directory containing downloaded Hunyuan3D-2.1, dinov2-giant, and RealESRGAN_x4plus.pth.",
    )
    parser.add_argument("--image", type=Path, default=None, help="Input concept/reference image (PNG/RGBA/JPG).")
    parser.add_argument("--mesh", type=Path, default=None, help="Existing untextured mesh for `--paint-only`.")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs" / "demo", help="Output directory.")
    parser.add_argument("--name", type=str, default="asset", help="Base name for output files.")

    # Mode selection
    parser.add_argument("--shape-only", action="store_true", help="Run only Stage 1 (Image -> 3D Shape GLB).")
    parser.add_argument("--paint-only", action="store_true", help="Run only Stage 2 (Mesh + Image -> PBR Textured GLB).")
    parser.add_argument("--verify-bit-exact", action="store_true", help="Run 0.00e+00 bit-exactness verification oracle.")
    parser.add_argument("--verify-shape-only", action="store_true", help="With --verify-bit-exact, verify only Shape models.")
    parser.add_argument("--verify-paint-only", action="store_true", help="With --verify-bit-exact, verify only Paint UNet.")

    # Shape options
    parser.add_argument("--dit-offload", choices=["auto", "block", "none"], default="auto", help="DiT VRAM streaming mode.")
    parser.add_argument("--steps", type=int, default=50, help="Shape diffusion steps (upstream default: 50).")
    parser.add_argument("--guidance", type=float, default=5.0, help="Shape CFG guidance scale (upstream default: 5.0).")
    parser.add_argument("--seed", type=int, default=1234, help="Shape RNG seed.")
    parser.add_argument("--octree-res", type=int, default=384, help="ShapeVAE octree resolution (256 / 384 / 512).")
    parser.add_argument("--num-chunks", type=int, default=8000, help="Volume decoder chunk size.")
    parser.add_argument("--no-flashvdm", action="store_true", help="Use HierarchicalVolumeDecoding instead of FlashVDM.")
    parser.add_argument("--no-rembg", action="store_true", help="Skip automatic background removal on opaque images.")
    parser.add_argument("--save-shape-latents", action="store_true", help="Save shape latents cache for fast re-meshing.")
    parser.add_argument("--load-shape-latents", type=Path, default=None, help="Load cached shape latents and skip DiT.")

    # Paint options
    parser.add_argument("--views", type=int, default=6, help="Number of multiview PBR views (6..9).")
    parser.add_argument("--paint-res", type=int, default=512, help="Multiview diffusion resolution (512 or 768).")
    parser.add_argument("--render-size", type=int, default=2048, help="Back-projection render size.")
    parser.add_argument("--tex-size", type=int, default=4096, help="UV bake texture size (downsampled 2x on GLB export unless --no-tex-downsample).")
    parser.add_argument("--paint-steps", type=int, default=15, help="PBR Paint UniPC steps (upstream default: 15).")
    parser.add_argument("--paint-guidance", type=float, default=3.0, help="PBR Paint CFG guidance scale.")
    parser.add_argument("--paint-seed", type=int, default=0, help="PBR Paint RNG seed.")
    parser.add_argument("--simplify-faces", type=int, default=40000, help="Target triangle count before UV unwrap (0 disables).")
    parser.add_argument("--inpaint-backend", choices=["gpu", "cv2"], default="gpu", help="4K UV dilation backend.")
    parser.add_argument("--no-esrgan", action="store_true", help="Skip RealESRGAN 4x view super-resolution.")
    parser.add_argument("--no-tex-downsample", action="store_true", help="Keep full 4K textures in GLB instead of 2K downsample.")
    parser.add_argument("--save-debug-views", action="store_true", help="Save generated multiview albedo/MR JPEGs.")
    parser.add_argument("--render-audit", action="store_true", help="Render 6-view GPU studio audit contact sheet.")

    args = parser.parse_args()

    if args.shape_only and args.paint_only:
        parser.error("--shape-only and --paint-only are mutually exclusive.")
    if args.verify_shape_only and args.verify_paint_only:
        parser.error("--verify-shape-only and --verify-paint-only are mutually exclusive.")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required.")

    print(
        f"[GPU] {torch.cuda.get_device_name(0)} | VRAM: {vram_stats_mb()['total_mb']:.0f} MB | "
        f"PyTorch {torch.__version__} (CUDA {torch.version.cuda})",
        flush=True,
    )

    if args.verify_bit_exact:
        results: Dict[str, Any] = {}
        ok = True
        if not args.verify_paint_only:
            shape_eng = LosslessShapeEngine(models_root=args.models_root, dit_offload=args.dit_offload)
            res_s = shape_eng.verify_bit_exact()
            results["shape"] = res_s
            ok = ok and bool(res_s.get("SHAPE_BIT_EXACT_PASS"))
            del shape_eng
            flush_cuda()
        if not args.verify_shape_only:
            paint_eng = LosslessPaintEngine(models_root=args.models_root)
            res_p = paint_eng.verify_bit_exact()
            results["paint"] = res_p
            ok = ok and bool(res_p.get("PAINT_BIT_EXACT_PASS"))
            del paint_eng
            flush_cuda()
        results["ALL_BIT_EXACT_PASS"] = ok
        print(f"ALL_BIT_EXACT_PASS = {ok}", flush=True)
        print(json.dumps(results, indent=2), flush=True)
        if not ok:
            raise SystemExit(1)
        return

    if args.image is None:
        raise ValueError("Provide --image <path> (or --verify-bit-exact).")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    t_total0 = time.perf_counter()
    telemetry: Dict[str, Any] = {
        "gpu": torch.cuda.get_device_name(0),
        "vram_total_mb": vram_stats_mb()["total_mb"],
        "stages": [],
    }

    shape_glb = args.out_dir / f"{args.name}_shape.glb"
    textured_glb = args.out_dir / f"{args.name}.glb"

    mesh_obj = None
    if not args.paint_only:
        shape_eng = LosslessShapeEngine(models_root=args.models_root, dit_offload=args.dit_offload)
        lat_save = (args.out_dir / f"{args.name}_shape_latents.pt") if args.save_shape_latents else None
        mesh_obj = shape_eng.generate_shape(
            image=args.image,
            steps=args.steps,
            guidance_scale=args.guidance,
            seed=args.seed,
            octree_resolution=args.octree_res,
            num_chunks=args.num_chunks,
            use_flashvdm=not args.no_flashvdm,
            remove_bg=not args.no_rembg,
            save_latents_path=lat_save,
            load_latents_path=args.load_shape_latents,
        )
        mesh_obj.export(str(shape_glb))
        telemetry["stages"].extend(shape_eng.telemetry)
        print(f"[OUT] Untextured shape saved: {shape_glb} ({shape_glb.stat().st_size / 1e6:.2f} MB)", flush=True)
        del shape_eng
        flush_cuda()
    else:
        if args.mesh is None:
            raise ValueError("--paint-only requires --mesh <path>.")
        shape_glb = args.mesh

    final_glb = shape_glb
    if not args.shape_only:
        paint_eng = LosslessPaintEngine(
            models_root=args.models_root,
            inpaint_backend=args.inpaint_backend,
            use_esrgan=not args.no_esrgan,
        )
        dbg_dir = (args.out_dir / "debug_views") if args.save_debug_views else None
        final_glb = paint_eng.paint_mesh(
            mesh_or_path=mesh_obj if mesh_obj is not None else shape_glb,
            image_path=args.image,
            output_glb_path=textured_glb,
            max_num_view=args.views,
            resolution=args.paint_res,
            render_size=args.render_size,
            texture_size=args.tex_size,
            steps=args.paint_steps,
            guidance_scale=args.paint_guidance,
            seed=args.paint_seed,
            simplify_faces=args.simplify_faces,
            downsample_tex_half=not args.no_tex_downsample,
            save_debug_views_dir=dbg_dir,
        )
        telemetry["stages"].extend(paint_eng.telemetry)
        print(f"[OUT] Textured PBR GLB saved: {final_glb} ({final_glb.stat().st_size / 1e6:.2f} MB)", flush=True)
        del paint_eng
        flush_cuda()

    telemetry["total_wall_s"] = round(time.perf_counter() - t_total0, 2)
    telemetry["max_peak_alloc_mb"] = max((s["peak_alloc_mb"] for s in telemetry["stages"]), default=0.0)
    telemetry["max_peak_reserved_mb"] = max((s["peak_reserved_mb"] for s in telemetry["stages"]), default=0.0)
    tele_path = args.out_dir / f"{args.name}_telemetry.json"
    tele_path.write_text(json.dumps(telemetry, indent=2), encoding="utf-8")
    print(
        f"[DONE] Total: {telemetry['total_wall_s']:.2f}s | "
        f"Max peak_alloc={telemetry['max_peak_alloc_mb']:.1f} MB | "
        f"Max peak_res={telemetry['max_peak_reserved_mb']:.1f} MB | "
        f"Telemetry: {tele_path}",
        flush=True,
    )

    if args.render_audit:
        from scripts.render_audit import render_glb_audit_sheet

        audit_jpg = args.out_dir / f"{args.name}_audit_6views.jpg"
        render_glb_audit_sheet(final_glb, audit_jpg, ref_image=args.image)
        print(f"[AUDIT] 6-view studio sheet saved: {audit_jpg}", flush=True)


if __name__ == "__main__":
    main()
