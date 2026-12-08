"""Fast GPU 6-view PBR studio turnaround renderer using `nvdiffrast` (zero Blender required).

Renders a crisp 2x3 contact sheet (Front, Front-Right 45°, Right 90°, Back 180°, Left 270°, Top-Front 35°)
plus optional reference concept side-by-side in ~0.4 s on GPU for visual QA & README showcase.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F
import trimesh


def _look_at(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    z = eye - target
    z = z / (np.linalg.norm(z) + 1e-8)
    x = np.cross(up, z)
    x = x / (np.linalg.norm(x) + 1e-8)
    y = np.cross(z, x)
    mv = np.eye(4, dtype=np.float32)
    mv[0, :3] = x
    mv[1, :3] = y
    mv[2, :3] = z
    mv[:3, 3] = -mv[:3, :3] @ eye
    return mv


def _persp(fovy_deg: float, aspect: float, near: float, far: float) -> np.ndarray:
    f = 1.0 / math.tan(math.radians(fovy_deg) * 0.5)
    p = np.zeros((4, 4), dtype=np.float32)
    p[0, 0] = f / aspect
    p[1, 1] = f
    p[2, 2] = -(far + near) / (far - near)
    p[2, 3] = -2.0 * far * near / (far - near)
    p[3, 2] = -1.0
    return p


@torch.no_grad()
def render_glb_audit_sheet(
    glb_path: str | Path,
    out_jpg: str | Path,
    ref_image: Optional[str | Path] = None,
    tile_size: int = 512,
) -> Path:
    import nvdiffrast.torch as dr

    glb_path = Path(glb_path)
    out_jpg = Path(out_jpg)
    out_jpg.parent.mkdir(parents=True, exist_ok=True)

    loaded = trimesh.load(str(glb_path), force="mesh")
    verts = np.asarray(loaded.vertices, dtype=np.float32)
    faces = np.asarray(loaded.faces, dtype=np.int32)
    # Center & normalize to unit sphere radius 0.9
    vmin, vmax = verts.min(axis=0), verts.max(axis=0)
    center = 0.5 * (vmin + vmax)
    scale = max(float(np.linalg.norm(verts - center, axis=1).max()), 1e-5)
    verts = (verts - center) * (0.9 / scale)

    v_normals = np.asarray(loaded.vertex_normals, dtype=np.float32)

    has_uv = getattr(loaded.visual, "uv", None) is not None
    mat = getattr(loaded.visual, "material", None)
    albedo_tex = getattr(mat, "baseColorTexture", None) if mat is not None else None
    mr_tex = getattr(mat, "metallicRoughnessTexture", None) if mat is not None else None

    dev = torch.device("cuda")
    ctx = dr.RasterizeCudaContext(device=dev)

    v_t = torch.from_numpy(verts).to(dev)
    f_t = torch.from_numpy(faces).to(dev)
    vn_t = torch.from_numpy(v_normals).to(dev)

    if has_uv and albedo_tex is not None:
        uv_np = np.asarray(loaded.visual.uv, dtype=np.float32).copy()
        uv_np[:, 1] = 1.0 - uv_np[:, 1]  # OpenGL bottom-left -> top-left image V
        uv_t = torch.from_numpy(uv_np).to(dev)
        alb_np = np.asarray(albedo_tex.convert("RGB"), dtype=np.float32) / 255.0
        alb_t = torch.from_numpy(alb_np).to(dev).unsqueeze(0).contiguous()  # [1, H, W, 3]
        if mr_tex is not None:
            mr_np = np.asarray(mr_tex.convert("RGB"), dtype=np.float32) / 255.0
            mr_t = torch.from_numpy(mr_np).to(dev).unsqueeze(0).contiguous()
        else:
            mr_t = None
    else:
        uv_t = None
        alb_t = None
        mr_t = None

    # 6 canonical angles (azim_deg, elev_deg, label)
    views = [
        (0, 10, "Front (0°)"),
        (45, 12, "Front-Right (45°)"),
        (90, 10, "Right (90°)"),
        (180, 10, "Back (180°)"),
        (270, 10, "Left (270°)"),
        (35, 38, "3/4 Top (35°, +38°)"),
    ]
    proj = _persp(38.0, 1.0, 0.1, 20.0)
    v_hom = torch.cat([v_t, torch.ones_like(v_t[:, :1])], dim=-1)

    tiles = []
    for az, el, label in views:
        az_r, el_r = math.radians(az), math.radians(el)
        dist = 2.95
        # glTF is Y-up, +Z front
        eye = np.array(
            [
                dist * math.cos(el_r) * math.sin(az_r),
                dist * math.sin(el_r),
                dist * math.cos(el_r) * math.cos(az_r),
            ],
            dtype=np.float32,
        )
        mv = _look_at(eye, np.zeros(3, dtype=np.float32), np.array([0.0, 1.0, 0.0], dtype=np.float32))
        mvp = torch.from_numpy(proj @ mv).to(dev)
        clip = (v_hom @ mvp.T).unsqueeze(0).contiguous()
        # Flip Y for top-down image
        clip[..., 1] = -clip[..., 1]

        rast, _ = dr.rasterize(ctx, clip, f_t, resolution=[tile_size, tile_size])
        alpha = (rast[..., 3:4] > 0).float()

        nrm_i, _ = dr.interpolate(vn_t.unsqueeze(0), rast, f_t)
        nrm_i = F.normalize(nrm_i, dim=-1)
        pos_i, _ = dr.interpolate(v_t.unsqueeze(0), rast, f_t)

        if uv_t is not None and alb_t is not None:
            uv_i, _ = dr.interpolate(uv_t.unsqueeze(0), rast, f_t)
            base_srgb = dr.texture(alb_t, uv_i, filter_mode="linear")
            base_lin = base_srgb.clamp(0.0, 1.0).pow(2.2)
            if mr_t is not None:
                mr_s = dr.texture(mr_t, uv_i, filter_mode="linear")
                rough = mr_s[..., 1:2].clamp(0.08, 1.0)
                metal = mr_s[..., 2:3].clamp(0.0, 1.0)
            else:
                rough = torch.full_like(alpha, 0.55)
                metal = torch.zeros_like(alpha)
        else:
            base_lin = torch.full((1, tile_size, tile_size, 3), 0.55, device=dev)
            rough = torch.full_like(alpha, 0.5)
            metal = torch.zeros_like(alpha)

        # Clean 3-point studio PBR lighting (key + fill + rim)
        view_dir = F.normalize(torch.from_numpy(eye).to(dev).view(1, 1, 1, 3) - pos_i, dim=-1)
        lights = [
            (F.normalize(torch.tensor([[[[0.6, 0.8, 0.7]]]], device=dev), dim=-1), torch.tensor([1.05, 1.02, 0.98], device=dev) * 2.1),
            (F.normalize(torch.tensor([[[[-0.8, 0.3, 0.5]]]], device=dev), dim=-1), torch.tensor([0.85, 0.92, 1.05], device=dev) * 0.85),
            (F.normalize(torch.tensor([[[[0.0, 0.6, -1.0]]]], device=dev), dim=-1), torch.tensor([1.0, 0.98, 0.95], device=dev) * 0.75),
        ]
        # Hemisphere ambient
        hemi = 0.5 * (nrm_i[..., 1:2] + 1.0)
        amb = (0.28 * hemi + 0.14 * (1.0 - hemi)) * base_lin * (1.0 - 0.5 * metal)
        color = amb
        f0 = 0.04 * (1.0 - metal) + base_lin * metal
        spec_pow = (2.0 / (rough * rough + 1e-4) - 2.0).clamp(2.0, 256.0)

        for ldir, lcol in lights:
            ndotl = (nrm_i * ldir).sum(dim=-1, keepdim=True).clamp(0.0, 1.0)
            hdir = F.normalize(ldir + view_dir, dim=-1)
            ndoth = (nrm_i * hdir).sum(dim=-1, keepdim=True).clamp(0.0, 1.0)
            spec = ((spec_pow + 2.0) / 8.0) * (ndoth ** spec_pow) * f0
            diff = base_lin * (1.0 - metal) / math.pi
            color = color + (diff + spec) * ndotl * lcol.view(1, 1, 1, 3)

        # Subtle ACES-like filmic curve + sRGB encode
        color = (color * (2.51 * color + 0.03)) / (color * (2.43 * color + 0.59) + 0.14)
        color = color.clamp(0.0, 1.0).pow(1.0 / 2.2)

        # Clean studio gradient backdrop
        bg_y = torch.linspace(0.24, 0.15, tile_size, device=dev).view(1, tile_size, 1, 1).expand(1, tile_size, tile_size, 3)
        img_t = color * alpha + bg_y * (1.0 - alpha)
        img_u8 = (img_t[0].clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).cpu().numpy()
        pil = Image.fromarray(img_u8, mode="RGB")
        draw = ImageDraw.Draw(pil)
        draw.rectangle([8, 8, 175, 32], fill=(20, 22, 28))
        draw.text((14, 14), label, fill=(235, 238, 245))
        tiles.append(pil)

    # Assemble 3x2 grid (optionally with reference image on left)
    grid = Image.new("RGB", (tile_size * 3, tile_size * 2), (24, 26, 32))
    for i, tile in enumerate(tiles):
        grid.paste(tile, ((i % 3) * tile_size, (i // 3) * tile_size))

    if ref_image is not None and Path(ref_image).is_file():
        ref = Image.open(ref_image).convert("RGBA")
        bg = Image.new("RGB", ref.size, (48, 52, 60))
        bg.paste(ref, mask=ref.getchannel("A"))
        bg.thumbnail((tile_size, tile_size * 2), Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (tile_size * 4, tile_size * 2), (32, 35, 42))
        canvas.paste(bg, ((tile_size - bg.width) // 2, (tile_size * 2 - bg.height) // 2))
        d = ImageDraw.Draw(canvas)
        d.rectangle([8, 8, 150, 32], fill=(20, 22, 28))
        d.text((14, 14), "Input Concept", fill=(235, 238, 245))
        canvas.paste(grid, (tile_size, 0))
        grid = canvas

    grid.save(str(out_jpg), quality=92)
    return out_jpg


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--glb", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ref", type=Path, default=None)
    ap.add_argument("--tile-size", type=int, default=512)
    a = ap.parse_args()
    render_glb_audit_sheet(a.glb, a.out, ref_image=a.ref, tile_size=a.tile_size)
    print(f"Saved: {a.out}")
