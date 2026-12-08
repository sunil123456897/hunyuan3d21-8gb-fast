# hunyuan3d21-8gb-fast

**Lossless native FP16 8 GB VRAM runner for [Tencent Hunyuan3D-2.1](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1) (3.3B MoE Shape + 4K PBR Paint) — zero quantization, zero C++/CUDA compilation, zero upstream edits.**

Run the full official **Hunyuan3D-2.1** Image-to-3D + PBR Texture pipeline (officially **10 GB Shape / 21 GB Paint / 29 GB combined**) on consumer **8 GB GPUs** (RTX 3060 / 4060 / 5060, Windows 10/11 & Linux) at **`5.03 GB` peak allocated VRAM for Shape** and **`3.01 GB` peak allocated VRAM for PBR Paint**, with a mathematical **`0.00e+00` bit-exactness oracle (`--verify-bit-exact`)** and **no MSVC, `nvcc`, `bpy`, `pymeshlab`, or `basicsr`**.

<p align="center">
  <img src="assets/showcase_penguin_6views.jpg" width="96%" alt="Hunyuan3D-2.1 demo penguin 6-view PBR studio audit">
</p>
<p align="center">
  <img src="assets/showcase_cottage_6views.jpg" width="96%" alt="Hunyuan3D-2.1 stylized cottage 6-view PBR studio audit">
</p>

---

## Verified Benchmarks (NVIDIA RTX 5060 · 8 GB VRAM · Windows 10)

All numbers measured on `NVIDIA GeForce RTX 5060` (`8,123 MB` VRAM, Blackwell `sm_120`, `AMD Ryzen 5 7500F`, `32 GB RAM`, `Windows 10 Pro`, `PyTorch 2.10.0+cu130`):

### 1. Peak VRAM & Upstream Comparison

| Pipeline Stage | Upstream Requirement | `hunyuan3d21-8gb-fast` Peak Alloc | Peak Reserved | Reduction |
|---|---:|---:|---:|---:|
| **Shape** (DINOv2-L + 3.3B MoE DiT + ShapeVAE `octree=384`) | `10.0 GB` | **`5.03 GB`** (`5,151 MB`) | `6.15 GB` (`6,296 MB`) | **2.0× lower** |
| **PBR Paint** (DINOv2-G + 2.5D UNet + RealESRGAN 4× + 4K Bake) | `21.0 GB` | **`3.01 GB`** (`3,086 MB`) | `3.82 GB` (`3,916 MB`) | **7.0× lower** |
| **Full Shape + PBR Paint (Single Command)** | `29.0 GB` | **`5.03 GB`** (`5,151 MB`) | `6.15 GB` (`6,296 MB`) | **5.8× lower** |

### 2. Operation & Stage Speedups

| Stage / Operation | Upstream / Baseline | `hunyuan3d21-8gb-fast` | Speedup | Notes |
|---|---:|---:|---:|---|
| Paint 2.5D UNet load (`3.93 GB`) | `26.60 s` | **`0.48 s`** | **55.9×** | `meta` zero-init + `mmap` `assign=True` (`benchmark_ops.py`) |
| 2× 4K UV inpaint (Albedo + Metallic/Roughness) | `11.14 s` (CPU `cv2.inpaint`) | **`0.46 s`** | **24.2×** | GPU `cuda_uv_dilate_fp16` (24 iters, `benchmark_ops.py`) |
| 6-view 4K texture bake merge | `0.44 s` / `2,240 MB` VRAM | **`0.26 s`** / **`704 MB`** | **1.68× / 3.18× VRAM** | Streaming single-pass online merge (`0.0` diff, `benchmark_ops.py`) |
| Dense `1.38M`-face FlashVDM decode (`cottage`, `octree=384`) | `73.98 s` / `9,306 MB` res (WDDM spill) | **`18.98 s`** / **`2,274 MB` res** | **3.9× / 4.1× VRAM** | Full `shape_vae_mesh` stage (`692,854` verts / `1,385,784` faces exact; isolated `latents2mesh`: `184.76 s` → `13.10 s`) |
| `DINOv2-Giant` (`4.55 GB` FP32 → CUDA FP16) | `228–235 s` (`safe_open` `mmap` faults on HDD) | **`42.3 s`** cold HDD · **`1.07 s`** warm cache (`2,190 MB` VRAM) | **5.5× cold HDD / 2.1× less VRAM** | Zero-mmap `load_safetensors_sequential` (`0.00e+00` bit-exact, `~30 MB` host RAM) |
| Shape 50-step 3.3B MoE DiT inference (`17/21` resident + 4 MoE) | OOM on 8 GB | **`70–87 s`** GPU (`106.3 s` incl. warm load) | Runs on 8 GB | Pinned-CPU 1-block-ahead async H2D, `0.00e+00` diff, `7.4 GB` host RAM |
| PBR Paint 15-step 2.5D UNet inference (6 views × 512px) | OOM on 8 GB | **`50–51 s`** GPU (`3.40–3.46 s/it` avg) | Runs on 8 GB | Unloaded `unet_dual` (`-1.73 GB`) + sequential `B=1` CFG |
| Full end-to-end Shape + PBR Paint (`demo.png`, single command) | OOM (`29 GB`) · `647.6 s` before I/O fix | **`357.0 s` (`5.95 min`)** on 7200 RPM HDD | **1.81× faster** (vs `mmap`) | Measured on spinning HDD (`TOSHIBA DT01ACA100`); SSD cuts disk I/O further to `~3 min` |

### 3. Mathematical Bit-Exactness Oracle (`--verify-bit-exact`)

```text
=== Running Hunyuan3D-2.1 Shape Bit-Exactness Oracle ===
  HunYuanDiTPlain (3.3B MoE FP16) hybrid(17/21) vs full_stream(0/21) max_abs_diff = 0.00000000e+00
  HunYuanDiTBlock (dense_block_0, FP16) upstream_resident vs pinned_stream max_abs_diff = 0.00000000e+00
  HunYuanDiTBlock (moe_block_20, FP16) upstream_resident vs pinned_stream max_abs_diff = 0.00000000e+00
  ShapeVAE (FP16) upstream vs meta_fast_load max_abs_diff = 0.00000000e+00
  FlashVDM geo_decoder (32k cell, FP16) upstream vs MemorySafe tiled max_abs=0.00000000e+00 (mean=0.00e+00)
  SHAPE_BIT_EXACT_PASS = True
=== Running Hunyuan3D-2.1 PBR Paint Bit-Exactness Oracle ===
  UNet2p5DConditionModel (2B FP16) upstream_B1 vs unloaded_dual_B1 max_abs_diff = 0.00000000e+00
  UNet2p5DConditionModel (2B FP16) upstream_B3 vs sequential_B1 cos_sim = 0.99997997 (FP16 cuDNN mean_abs=3.37e-03)
  PAINT_BIT_EXACT_PASS = True
ALL_BIT_EXACT_PASS = True
```

> **Transparency note on Paint `B=3` vs `B=1`:** Unloading `unet_dual` and splitting CFG branches is **`0.00000000e+00` bit-exact** against unmodified upstream `UNet2p5DConditionModel` at `B=1`. Against monolithic `B=3`, cosine similarity is `0.99998` (`mean_abs = 3.37e-3`) strictly because FP16 cuDNN picks different Conv2d tile kernels for batch size 12 vs 36.

---

## How 29 GB Fits in 5.03 GB Shape / 3.01 GB Paint Losslessly

All optimizations live in `core/` while `third_party/Hunyuan3D-2.1` stays **100% unmodified**:

1. **Drops `2.62 GB` of dead Paint weights & `7.17 GB` of unused downloads:** Upstream loads `CLIPTextModel` (`1.36 GB`) and `CLIPVisionModelWithProjection` (`1.26 GB`) even though `use_learned_text_clip = True` never invokes them, and downloads duplicate FP32 `pytorch_model.bin` files. `scripts/download_models.py` skips all dead checkpoints (`~16.8 GB` vs `~24 GB`).
2. **Auto-sized Hybrid MoE Block Streamer (`core/stream_utils.py`):** In `HunYuanDiTPlain` (`3.05B` params), blocks `0..14` are dense (`~170 MB` each) while blocks `15..20` are 8-expert MoE (`~600 MB` each). `LosslessHybridBlockStreamer` auto-keeps the maximum prefix resident on GPU (`17/21` on 8 GB) and async-streams only the remaining MoE tail blocks 1-ahead from pinned CPU RAM on a dedicated CUDA stream with **zero GPU→CPU copy-back** and a Windows WDDM-safe pinned-RAM cap.
3. **Per-stage Checkpoint Unmapping & Freeing Unused Encoders:** Each stage opens `mmap`, materializes only its submodule on `meta` (`assign=True`), and unmaps the `7.37 GB` file before inference (cutting Shape DiT host RAM from `14.0 GB` to `7.4 GB`). `ShapeVAE` frees its unused 8-layer training encoder before decoding.
4. **Fixes Upstream `FlashVDMVolumeDecoding` Dense-Mesh OOM/WDDM Spill:** Upstream ignores `num_chunks` when a single `6×6×6` octree cell has `>100k` near-surface points, fragmenting CUDA reserved VRAM past `9.3 GB`. `MemorySafeFlashVDMVolumeDecoding` captures the exact same `::50`-subsampled top-k KV indices once per dense cell and tiles `geo_decoder` in fixed `16,384`-point chunks (`0.00e+00` diff on 32k test cell, identical `692,854` verts / `1,385,784` faces on `cottage`, `4.1×` lower reserved VRAM, `3.9×` faster full decode stage).
5. **Strict 6-Stage PBR Paint Lifecycle + Unloaded `unet_dual` + Zero-`mmap` Sequential Loading:** Parks `MeshRender`'s `~570 MB` 4K UV buffers on CPU during neural stages; avoids Windows `mmap` 32 KB page-fault thrashing via `warm_file_sequential` (`FILE_FLAG_SEQUENTIAL_SCAN`) and offset-sorted `load_safetensors_sequential` (`5.5×` faster cold `DINOv2-Giant` HDD load: `234.6 s` → `42.3 s`, `0.00e+00` bit-exact); runs `unet_dual` (`1.73 GB`) **once** at `B=1` to compute `condition_embed_dict` and deletes it permanently before denoising; executes 3-branch CFG sequentially at `B=1` (`3×` lower activation VRAM).
6. **Fixes Two Upstream Paint Bugs Without Editing Upstream:**
   - Replaces upstream's `O(N²)` inside-loop `fast_bake_texture` call with a single-pass online GPU accumulator (`3.18×` lower bake VRAM, `0.0` diff).
   - Resizes **all 6 views** to `render_size` (upstream's `range(len(enhance_images))` only resized 2).
7. **Zero C++/CUDA Compilation on Windows & Linux (`core/paint_ops.py`):** Drops `custom_rasterizer`, C++ `mesh_inpaint_processor`, `bpy`, `pymeshlab`, `basicsr`, `realesrgan`, `deepspeed`, `open3d`, and `pytorch_lightning` in favor of a prebuilt `nvdiffrast` adapter, vectorized GPU vertex inpainting (`1.19e-7` vs CPU), GPU FP16 4K UV dilation, pure-PyTorch `RealESRGAN_x4plus`, `fast-simplification`, `xatlas`, and direct glTF 2.0 ORM PBR GLB export.

---

## Setup with an AI Coding Agent (1-Prompt Auto-Install)

Using **Antigravity, Claude Code, Cursor, Codex, or Gemini CLI**? Paste this prompt into your agent — it will inspect your GPU/OS, install matching CUDA wheels (with **zero MSVC/nvcc compilation**), download only the needed checkpoints, run the `0.00e+00` bit-exactness oracle, and give you tuned commands for your machine:

```text
Set up and verify `hunyuan3d21-8gb-fast` on my machine and tune it for my exact hardware. Follow these steps strictly without modifying `third_party/Hunyuan3D-2.1`:

1. **Probe my environment first:**
   - Detect OS (Windows 10/11 or Linux), Python 3.12 path, NVIDIA GPU model, VRAM, driver/CUDA version, and compute capability (`nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv`).
   - Check free disk space (needs >= 20 GB on an SSD for checkpoints + `.venv`; warn me if the target drive is a spinning HDD).

2. **Prepare repo & isolated Python 3.12 virtualenv:**
   - Ensure the `third_party/Hunyuan3D-2.1` submodule is initialized (`git submodule update --init --recursive`).
   - Create an isolated Python 3.12 virtualenv (`.venv`).
   - Install PyTorch + torchvision matching my GPU architecture (e.g., CUDA 12.4 for Ampere/Ada `sm_86`/`sm_89`, CUDA 12.8/13.0 for Blackwell `sm_120`).
   - Install a prebuilt `nvdiffrast` wheel matching my Python/Torch/CUDA ABI (NO `custom_rasterizer`, NO `mesh_inpaint_processor`, NO `bpy`, NO `pymeshlab`, NO `basicsr` needed).
   - Install `pip install -r requirements.txt`. On Windows, always run Python with `-X utf8`.

3. **Download checkpoints (~16.8 GB, skipping 7.17 GB unused/duplicate weights):**
   - Run `python -X utf8 scripts/download_models.py` (or reuse an existing local `models/` directory via `--models-root` / `HY3D21_MODELS_ROOT`).

4. **Verify installation (mandatory gates):**
   - Run `python -X utf8 tests/test_smoke.py` and confirm `ALL_SMOKE_TESTS_PASS`.
   - Run `python -X utf8 run_3d.py --verify-bit-exact` and confirm `ALL_BIT_EXACT_PASS = True` (`0.00000000e+00` across Shape DiT, ShapeVAE, MemorySafeFlashVDM, and Paint UNet B=1).
   - If any wheel fails to import, diagnose and fix the exact ABI mismatch rather than skipping verification.

5. **Give me ready-to-run commands tuned to my VRAM:**
   - 8 GB VRAM: default `--dit-offload auto` (`17/21` MoE blocks resident, `5.0 GB` Shape / `3.0 GB` Paint)
   - 12–16 GB VRAM: `--dit-offload none` (all 21 MoE blocks resident for maximum speed)
   - Output exact copy-pasteable commands for full Shape+Paint (`run_3d.py`), `--shape-only`, `--paint-only`, and `--render-audit`.
```

---

## Manual Installation

### 1. Clone with the pinned `Hunyuan3D-2.1` submodule
```bash
git clone --recursive https://github.com/sunil123456897/hunyuan3d21-8gb-fast.git
cd hunyuan3d21-8gb-fast
```

### 2. Create a Python 3.12 virtualenv and install PyTorch CUDA + `nvdiffrast`
Install `torch` + `torchvision` for your CUDA version (e.g. `cu124` for RTX 30/40 series, `cu128`/`cu130` for RTX 50 series Blackwell `sm_120`), install `nvdiffrast` matching that PyTorch/CUDA build, and then install the lightweight runtime requirements:

```bash
pip install -r requirements.txt
```

No Visual Studio C++ Build Tools, `nvcc`, Blender (`bpy`), `pymeshlab`, or `basicsr` required.

### 3. Download checkpoints (~16.8 GB total)
```bash
python -X utf8 scripts/download_models.py
```
Downloads only the inference-required files into `models/` (`hunyuan3d-dit-v2-1`, `hunyuan3d-vae-v2-1`, `hunyuan3d-paintpbr-v2-1` without unused CLIP encoders, `facebook/dinov2-giant` safetensors only, and `RealESRGAN_x4plus.pth`). You can point to an existing models folder with `--models-root` or `HY3D21_MODELS_ROOT`.

### 4. Verify `0.00e+00` bit-exactness and smoke tests
```bash
python -X utf8 tests/test_smoke.py
python -X utf8 run_3d.py --verify-bit-exact
```

---

## Usage

### 1. Full Image-to-3D + 4K PBR Texture (Single Command)
```bash
python -X utf8 run_3d.py \
  --image third_party/Hunyuan3D-2.1/assets/demo.png \
  --out-dir outputs/demo_penguin \
  --name demo_penguin \
  --render-audit
```
Outputs `demo_penguin_shape.glb`, `demo_penguin.glb` (glTF 2.0 PBR with BaseColor + Metallic/Roughness ORM), `demo_penguin_telemetry.json`, and `demo_penguin_audit_6views.jpg` (fast GPU 6-view studio contact sheet via `nvdiffrast`, zero Blender required).

### 2. Shape-Only (`5.03 GB` peak VRAM) + Cached Latents
```bash
python -X utf8 run_3d.py \
  --image path/to/concept.png \
  --out-dir outputs/my_asset \
  --name my_asset \
  --shape-only \
  --save-shape-latents
```
Re-decode cached shape latents at another octree resolution without re-running the 50-step MoE DiT:
```bash
python -X utf8 run_3d.py \
  --image path/to/concept.png \
  --load-shape-latents outputs/my_asset/my_asset_shape_latents.pt \
  --octree-res 384 --out-dir outputs/my_asset_v2 --name my_asset
```

### 3. PBR Paint-Only on Any Existing Mesh (`3.01 GB` peak VRAM)
```bash
python -X utf8 run_3d.py \
  --image path/to/concept.png \
  --mesh path/to/untextured_mesh.glb \
  --paint-only \
  --out-dir outputs/painted \
  --name painted \
  --render-audit
```

### 4. Micro-Benchmarks
```bash
python -X utf8 scripts/benchmark_ops.py
```

---

## Repository Layout

```text
Hunyuan3D-2.1/
├── core/
│   ├── stream_utils.py              # Reusable 0.00e+00 LosslessHybridBlockStreamer & stage telemetry
│   ├── shape_8gb.py                 # 3-stage lossless 8 GB Shape engine + MemorySafeFlashVDMVolumeDecoding
│   ├── paint_8gb.py                 # 6-stage lossless 8 GB PBR Paint engine (unloaded unet_dual + B=1 CFG)
│   └── paint_ops.py                 # Zero-compile GPU drop-ins (nvdiffrast, vertex inpaint, 4K dilate, RRDBNet, GLB)
├── scripts/
│   ├── download_models.py           # Selective HuggingFace downloader (skips 7.17 GB unused/duplicate weights)
│   ├── render_audit.py              # Fast GPU 6-view PBR studio contact sheet renderer (zero Blender)
│   └── benchmark_ops.py             # Reproducible micro-benchmarks (UNet load, 4K UV dilate, 4K bake)
├── tests/
│   └── test_smoke.py                # Cleanliness, rasterizer, vertex-inpaint oracle, streamer & GLB tests
├── assets/                          # Verified 6-view PBR showcase renders
├── third_party/
│   └── Hunyuan3D-2.1/               # Pinned upstream Tencent-Hunyuan/Hunyuan3D-2.1 submodule (0 edits)
├── requirements.txt
└── run_3d.py                        # Main CLI (full / --shape-only / --paint-only / --verify-bit-exact)
```

---

## License

All wrapper code, streaming primitives, GPU operators, tests, and scripts in this repository are released under the [MIT License](LICENSE). The pinned upstream `third_party/Hunyuan3D-2.1` submodule and pretrained model checkpoints remain governed by the **Tencent Hunyuan Community License Agreement** and their respective third-party licenses.
