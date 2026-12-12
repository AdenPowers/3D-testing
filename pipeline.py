import base64
import io
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageFilter
import trimesh
from huggingface_hub import hf_hub_download

def _encode_pil_png_b64(pil_img: Image.Image) -> str:
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")

def _colorize_depth_inferno(depth_norm: np.ndarray, fg_mask: np.ndarray) -> Image.Image:
    t = np.clip(depth_norm, 0.0, 1.0)
    r = np.clip(1.5 * t - 0.1, 0.0, 1.0)
    g = np.clip(1.5 * t - 0.5, 0.0, 1.0)
    b = np.clip(np.sin(np.pi * t) * 0.85 + 0.15 * (1.0 - t), 0.0, 1.0)
    rgb = (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)
    rgb[~fg_mask] = (28, 30, 36)
    return Image.fromarray(rgb, mode="RGB")

class DepthToMeshPipeline:
    def __init__(self):
        depth_model_path = hf_hub_download(
            repo_id="onnx-community/depth-anything-v2-small",
            filename="onnx/model.onnx",
        )
        self.depth_session = ort.InferenceSession(
            depth_model_path, providers=["CPUExecutionProvider"]
        )
        self.depth_input_name = self.depth_session.get_inputs()[0].name
        self.seg_sessions = {}

    def _get_seg_session(self, model_name: str):
        if model_name not in self.seg_sessions:
            filename = (
                "isnet-general-use.onnx" if model_name == "isnet" else "u2netp.onnx"
            )
            seg_path = hf_hub_download(
                repo_id="tomjackson2023/rembg", filename=filename
            )
            sess = ort.InferenceSession(
                seg_path, providers=["CPUExecutionProvider"]
            )
            self.seg_sessions[model_name] = (sess, sess.get_inputs()[0].name)
        return self.seg_sessions[model_name]

    def predict_mask(
        self, pil_rgb: Image.Image, seg_model: str = "u2netp"
    ) -> np.ndarray:
        w, h = pil_rgb.size
        sess, input_name = self._get_seg_session(seg_model)
        size = 1024 if seg_model == "isnet" else 320

        resized = pil_rgb.resize((size, size), Image.Resampling.BILINEAR)
        tensor = np.asarray(resized, dtype=np.float32) / 255.0

        if seg_model == "isnet":
            tensor = tensor - 0.5
        else:
            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
            std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
            tensor = (tensor - mean) / std

        tensor = np.ascontiguousarray(np.transpose(tensor, (2, 0, 1))[None, ...])

        pred = sess.run(None, {input_name: tensor})[0]
        mask = np.squeeze(pred).astype(np.float32)

        if mask.min() < -0.05 or mask.max() > 1.05:
            mask = 1.0 / (1.0 + np.exp(-np.clip(mask, -20.0, 20.0)))
        else:
            mask = np.clip(mask, 0.0, 1.0)

        mask_pil = Image.fromarray((mask * 255).astype(np.uint8), mode="L")
        mask_pil = mask_pil.resize((w, h), Image.Resampling.BILINEAR).filter(
            ImageFilter.GaussianBlur(radius=1.2)
        )
        return np.asarray(mask_pil, dtype=np.float32) / 255.0

    def predict_depth(self, pil_rgb: Image.Image) -> np.ndarray:
        resized = pil_rgb.resize((518, 518), Image.Resampling.BICUBIC)
        tensor = np.asarray(resized, dtype=np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        tensor = (tensor - mean) / std
        tensor = np.ascontiguousarray(np.transpose(tensor, (2, 0, 1))[None, ...])

        depth = self.depth_session.run(None, {self.depth_input_name: tensor})[0]
        return np.squeeze(depth).astype(np.float32)

    def compile_mesh(
        self,
        image_path: str,
        grid_size: int = 200,
        depth_scale: float = 0.40,
        isolate_subject: bool = True,
        mask_threshold: float = 0.25,
        seg_model: str = "u2netp",
    ) -> dict:
        with Image.open(image_path) as pil_in:
            jpg_buf = io.BytesIO()
            pil_in.convert("RGB").save(jpg_buf, format="JPEG", quality=95)
            jpg_buf.seek(0)
            pil_full_rgb = Image.open(jpg_buf).convert("RGB")

        full_w, full_h = pil_full_rgb.size

        proxy_side = 1024
        if max(full_w, full_h) > proxy_side:
            pil_work = pil_full_rgb.copy()
            pil_work.thumbnail((proxy_side, proxy_side), Image.Resampling.LANCZOS)
        else:
            pil_work = pil_full_rgb

        ww, wh = pil_work.size

        mask_work = (
            self.predict_mask(pil_work, seg_model=seg_model)
            if isolate_subject
            else np.ones((wh, ww), dtype=np.float32)
        )

        depth_raw = self.predict_depth(pil_work)
        depth_pil = Image.fromarray(depth_raw, mode="F").resize(
            (ww, wh), Image.Resampling.BILINEAR
        )
        depth_work = np.asarray(depth_pil, dtype=np.float32)

        if isolate_subject:
            fg_pixels = np.where(mask_work >= mask_threshold)
            if len(fg_pixels[0]) > 10:
                pad = 8
                wy0 = max(0, int(fg_pixels[0].min()) - pad)
                wy1 = min(wh, int(fg_pixels[0].max()) + pad)
                wx0 = max(0, int(fg_pixels[1].min()) - pad)
                wx1 = min(ww, int(fg_pixels[1].max()) + pad)
            else:
                wy0, wy1, wx0, wx1 = 0, wh, 0, ww
        else:
            wy0, wy1, wx0, wx1 = 0, wh, 0, ww

        crop_rgb_work = np.asarray(pil_work, dtype=np.uint8)[wy0:wy1, wx0:wx1]
        crop_mask = mask_work[wy0:wy1, wx0:wx1]
        crop_depth = depth_work[wy0:wy1, wx0:wx1]

        scale_x = full_w / float(ww)
        scale_y = full_h / float(wh)
        fy0 = max(0, int(round(wy0 * scale_y)))
        fy1 = min(full_h, int(round(wy1 * scale_y)))
        fx0 = max(0, int(round(wx0 * scale_x)))
        fx1 = min(full_w, int(round(wx1 * scale_x)))
        pil_tex = pil_full_rgb.crop((fx0, fy0, fx1, fy1))
        tex_w, tex_h = pil_tex.size

        fg_bool_work = (
            (crop_mask >= mask_threshold)
            if isolate_subject
            else np.ones(crop_mask.shape, dtype=bool)
        )
        cutout_rgba = np.dstack(
            [crop_rgb_work, (fg_bool_work.astype(np.uint8)) * 255]
        )
        stage1_b64 = _encode_pil_png_b64(Image.fromarray(cutout_rgba, mode="RGBA"))

        if np.any(fg_bool_work):
            d_min, d_max = crop_depth[fg_bool_work].min(), crop_depth[fg_bool_work].max()
        else:
            d_min, d_max = crop_depth.min(), crop_depth.max()

        if d_max - d_min > 1e-6:
            depth_norm = np.clip((crop_depth - d_min) / (d_max - d_min), 0.0, 1.0)
        else:
            depth_norm = np.zeros_like(crop_depth)

        stage2_b64 = _encode_pil_png_b64(_colorize_depth_inferno(depth_norm, fg_bool_work))

        aspect = tex_w / float(tex_h)
        gh = grid_size
        gw = max(2, int(grid_size * aspect))

        depth_grid = np.asarray(
            Image.fromarray(depth_norm, mode="F").resize((gw, gh), Image.Resampling.BILINEAR),
            dtype=np.float32,
        )
        mask_grid = np.asarray(
            Image.fromarray(crop_mask, mode="F").resize((gw, gh), Image.Resampling.BILINEAR),
            dtype=np.float32,
        )

        xs = np.linspace(-0.5 * aspect, 0.5 * aspect, gw, dtype=np.float32)
        ys = np.linspace(0.5, -0.5, gh, dtype=np.float32)
        xx, yy = np.meshgrid(xs, ys)
        zz = (depth_grid - 0.5) * depth_scale
        vertices = np.stack([xx, yy, zz], axis=-1).reshape(-1, 3)

        us = np.linspace(0.0, 1.0, gw, dtype=np.float32)
        vs = np.linspace(1.0, 0.0, gh, dtype=np.float32)
        uu, vv = np.meshgrid(us, vs)
        uvs = np.stack([uu, vv], axis=-1).reshape(-1, 2)

        idx = np.arange(gh * gw, dtype=np.int32).reshape(gh, gw)
        v00 = idx[:-1, :-1].ravel()
        v10 = idx[:-1, 1:].ravel()
        v01 = idx[1:, :-1].ravel()
        v11 = idx[1:, 1:].ravel()

        faces = np.vstack([
            np.stack([v00, v01, v10], axis=-1),
            np.stack([v10, v01, v11], axis=-1),
        ])

        if isolate_subject:
            fg_flat = (mask_grid >= mask_threshold).ravel()
            valid_faces = (
                fg_flat[faces[:, 0]] & fg_flat[faces[:, 1]] & fg_flat[faces[:, 2]]
            )
            faces = faces[valid_faces]

        material = trimesh.visual.material.PBRMaterial(
            baseColorTexture=pil_tex,
            metallicFactor=0.0,
            roughnessFactor=0.85,
            doubleSided=True,
        )
        visuals = trimesh.visual.TextureVisuals(uv=uvs, material=material)

        mesh = trimesh.Trimesh(
            vertices=vertices, faces=faces, visual=visuals, process=False
        )
        if isolate_subject:
            mesh.remove_unreferenced_vertices()
        if len(mesh.vertices) > 0:
            mesh.vertices -= mesh.centroid

        return {
            "mesh": mesh,
            "stage1_cutout_b64": stage1_b64,
            "stage2_depth_b64": stage2_b64,
            "texture_res": f"{tex_w}x{tex_h}",
        }
