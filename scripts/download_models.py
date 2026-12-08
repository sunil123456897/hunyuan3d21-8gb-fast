"""Download Hunyuan3D-2.1 checkpoints into a clean local `models/` directory.

Skips unused dead-weight components by default (`text_encoder` 1.36 GB, `image_encoder` 1.26 GB,
and duplicate `dinov2-giant/pytorch_model.bin` 4.55 GB), saving ~7.2 GB of bandwidth & disk space
while remaining 100% mathematically bit-exact (`0.00e+00`) for Shape + PBR Paint inference.
"""

from __future__ import annotations

import argparse
import os
import urllib.request
from pathlib import Path

from huggingface_hub import snapshot_download

REPO_ROOT = Path(__file__).resolve().parent.parent
REALESRGAN_URL = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth"


def download_file(url: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file() and dst.stat().st_size > 1_000_000:
        print(f"[SKIP] Already present: {dst} ({dst.stat().st_size / 1e6:.1f} MB)", flush=True)
        return
    tmp = dst.with_suffix(dst.suffix + ".part")
    print(f"[DL] {url} -> {dst}", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "hunyuan3d21-8gb-fast/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "wb") as f:
        total = int(resp.headers.get("Content-Length", 0))
        done = 0
        while True:
            chunk = resp.read(4 * 1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if total > 0:
                print(f"\r  {done / 1e6:.1f} / {total / 1e6:.1f} MB ({100.0 * done / total:.1f}%)", end="", flush=True)
    print("", flush=True)
    tmp.replace(dst)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Hunyuan3D-2.1 + DINOv2-Giant + RealESRGAN weights.")
    parser.add_argument(
        "--models-root",
        type=Path,
        default=Path(os.environ.get("HY3D21_MODELS_ROOT", str(REPO_ROOT / "models"))),
        help="Target root directory for downloaded checkpoints.",
    )
    parser.add_argument("--shape-only", action="store_true", help="Only download Shape DiT + VAE (~8.0 GB).")
    parser.add_argument(
        "--include-unused",
        action="store_true",
        help="Also download unused CLIP text_encoder/image_encoder weights (+2.62 GB).",
    )
    args = parser.parse_args()
    root = args.models_root.resolve()
    root.mkdir(parents=True, exist_ok=True)

    hy3d_dir = root / "Hunyuan3D-2.1"
    allow_patterns = [
        "hunyuan3d-dit-v2-1/config.yaml",
        "hunyuan3d-dit-v2-1/model.fp16.ckpt",
        "hunyuan3d-vae-v2-1/config.yaml",
        "hunyuan3d-vae-v2-1/model.fp16.ckpt",
    ]
    if not args.shape_only:
        allow_patterns.extend(
            [
                "hunyuan3d-paintpbr-v2-1/model_index.json",
                "hunyuan3d-paintpbr-v2-1/scheduler/*",
                "hunyuan3d-paintpbr-v2-1/unet/*",
                "hunyuan3d-paintpbr-v2-1/vae/*",
            ]
        )
        if args.include_unused:
            allow_patterns.extend(
                [
                    "hunyuan3d-paintpbr-v2-1/text_encoder/*",
                    "hunyuan3d-paintpbr-v2-1/tokenizer/*",
                    "hunyuan3d-paintpbr-v2-1/image_encoder/*",
                    "hunyuan3d-paintpbr-v2-1/feature_extractor/*",
                ]
            )

    print(f"[1/3] Downloading tencent/Hunyuan3D-2.1 -> {hy3d_dir}", flush=True)
    snapshot_download(
        repo_id="tencent/Hunyuan3D-2.1",
        local_dir=str(hy3d_dir),
        allow_patterns=allow_patterns,
    )

    if not args.shape_only:
        dino_dir = root / "dinov2-giant"
        print(f"[2/3] Downloading facebook/dinov2-giant (safetensors only) -> {dino_dir}", flush=True)
        snapshot_download(
            repo_id="facebook/dinov2-giant",
            local_dir=str(dino_dir),
            allow_patterns=["*.json", "model.safetensors"],
        )

        esrgan_path = root / "RealESRGAN_x4plus.pth"
        print(f"[3/3] Downloading RealESRGAN_x4plus.pth -> {esrgan_path}", flush=True)
        download_file(REALESRGAN_URL, esrgan_path)

    print(f"ALL_MODELS_READY: {root}", flush=True)


if __name__ == "__main__":
    main()
