import base64
import io
import numpy as np
import onnxruntime as ort
from PIL import Image
from skimage.measure import marching_cubes
import trimesh
from huggingface_hub import hf_hub_download


def _encode_png_b64(pil_img: Image.Image) -> str:
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _sample_triplanes(triplanes: np.ndarray, coords: np.ndarray) -> np.ndarray:
    """Bilinearly sample [1, 3, C, H, W] triplanes at normalized coords [-1, 1] of shape [N, 3]."""
    _, _, C, H, W = triplanes.shape
    N = coords.shape[0]
    planes = [
        (coords[:, 0], coords[:, 1]),  # XY
        (coords[:, 0], coords[:, 2]),  # XZ
        (coords[:, 1], coords[:, 2]),  # YZ
    ]
    out = np.empty((N, 3 * C), dtype=np.float32)

    for p_idx, (u_norm, v_norm) in enumerate(planes):
        plane = triplanes[0, p_idx]  # [C, H, W]
        u = (u_norm + 1.0) * 0.5 * (W - 1)
        v = (v_norm + 1.0) * 0.5 * (H - 1)
        u0 = np.clip(np.floor(u).astype(np.int32), 0, W - 2)
        v0 = np.clip(np.floor(v).astype(np.int32), 0, H - 2)
        du = (u - u0).astype(np.float32)
        dv = (v - v0).astype(np.float32)

        w00 = (1.0 - du) * (1.0 - dv)
        w10 = du * (1.0 - dv)
        w01 = (1.0 - du) * dv
        w11 = du * dv

        val = (
            plane[:, v0, u0] * w00
            + plane[:, v0, u0 + 1] * w10
            + plane[:, v0 + 1, u0] * w01
            + plane[:, v0 + 1, u0 + 1] * w11
        )
        out[:, p_idx * C : (p_idx + 1) * C] = val.T

    return out


class TripoSRPipeline:
    def __init__(self):
        model_dir = "models/triposr"
        enc_path = hf_hub_download(
            repo_id="cgb/triposr-onnx-webgpu",
            filename="triplane_q8.onnx",
            local_dir=model_dir,
        )
        hf_hub_download(
            repo_id="cgb/triposr-onnx-webgpu",
            filename="triplane_q8.onnx.data",
            local_dir=model_dir,
        )
        dec_path = hf_hub_download(
            repo_id="cgb/triposr-onnx-webgpu",
            filename="decoder.onnx",
            local_dir=model_dir,
        )
        self.enc_sess = ort.InferenceSession(
            enc_path, providers=["CPUExecutionProvider"]
        )
        self.dec_sess = ort.InferenceSession(
            dec_path, providers=["CPUExecutionProvider"]
        )
        self.enc_in = self.enc_sess.get_inputs()[0].name
        self.dec_in = self.dec_sess.get_inputs()[0].name

    def _prepare_512_gray(
        self, pil_rgb: Image.Image, mask: np.ndarray, threshold: float
    ) -> tuple[np.ndarray, Image.Image, Image.Image]:
        fg = mask >= threshold
        ys, xs = np.where(fg)
        if len(ys) > 10:
            y0, y1 = int(ys.min()), int(ys.max()) + 1
            x0, x1 = int(xs.min()), int(xs.max()) + 1
        else:
            w, h = pil_rgb.size
            x0, y0, x1, y1 = 0, 0, w, h

        rgb_crop = np.asarray(pil_rgb, dtype=np.float32)[y0:y1, x0:x1] / 255.0
        alpha_crop = np.clip(mask[y0:y1, x0:x1], 0.0, 1.0)
        comp = rgb_crop * alpha_crop[..., None] + (1.0 - alpha_crop[..., None]) * 0.5

        ch, cw = comp.shape[:2]
        side = max(1, int(round(max(ch, cw) / 0.85)))
        canvas = np.full((side, side, 3), 0.5, dtype=np.float32)
        ox = (side - cw) // 2
        oy = (side - ch) // 2
        canvas[oy : oy + ch, ox : ox + cw] = comp

        pil_512 = Image.fromarray((canvas * 255).astype(np.uint8)).resize(
            (512, 512), Image.Resampling.LANCZOS
        )
        cutout_rgba = np.dstack(
            [(rgb_crop * 255).astype(np.uint8), (fg[y0:y1, x0:x1].astype(np.uint8)) * 255]
        )
        pil_cutout = Image.fromarray(cutout_rgba, mode="RGBA")

        tensor = np.transpose(
            np.asarray(pil_512, dtype=np.float32) / 255.0, (2, 0, 1)
        )[None, ...]
        return np.ascontiguousarray(tensor), pil_cutout, pil_512

    def compile_mesh(
        self,
        image_path: str,
        mask_fn,
        seg_model: str = "u2netp",
        mask_threshold: float = 0.25,
        grid_res: int = 128,
        iso_threshold: float = 15.0,
    ) -> dict:
        with Image.open(image_path) as pil_in:
            pil_rgb = pil_in.convert("RGB")
        if max(pil_rgb.size) > 1024:
            pil_rgb.thumbnail((1024, 1024), Image.Resampling.LANCZOS)

        mask = mask_fn(pil_rgb, seg_model=seg_model)
        img_tensor, pil_cutout, pil_512 = self._prepare_512_gray(
            pil_rgb, mask, mask_threshold
        )

        triplanes = self.enc_sess.run(None, {self.enc_in: img_tensor})[0]

        lin = np.linspace(-0.85, 0.85, grid_res, dtype=np.float32)
        gx, gy, gz = np.meshgrid(lin, lin, lin, indexing="ij")
        pts = np.stack([gx, gy, gz], axis=-1).reshape(-1, 3)

        densities = np.empty(pts.shape[0], dtype=np.float32)
        chunk = 65536
        for start in range(0, pts.shape[0], chunk):
            feats = _sample_triplanes(triplanes, pts[start : start + chunk])
            dens_out = self.dec_sess.run(None, {self.dec_in: feats})[0]
            densities[start : start + chunk] = dens_out.reshape(-1)

        vol = densities.reshape(grid_res, grid_res, grid_res)
        v_min, v_max = float(vol.min()), float(vol.max())
        if v_max <= v_min + 1e-6:
            raise ValueError("TripoSR produced an empty density volume for this input.")
        if not (v_min < iso_threshold < v_max):
            iso_threshold = v_min + (v_max - v_min) * 0.5

        verts, faces, normals, _ = marching_cubes(vol, level=iso_threshold)
        verts_norm = (verts / (grid_res - 1)) * 1.70 - 0.85

        vert_feats = _sample_triplanes(triplanes, verts_norm.astype(np.float32))
        dec_outs = self.dec_sess.run(None, {self.dec_in: vert_feats})
        rgb = np.clip(dec_outs[1], 0.0, 1.0)
        rgba = np.hstack(
            [(rgb * 255).astype(np.uint8), np.full((len(rgb), 1), 255, dtype=np.uint8)]
        )

        # Align TripoSR Z-up/Y-forward coordinates to standard glTF Y-up
        verts_gltf = np.stack(
            [verts_norm[:, 1], verts_norm[:, 2], verts_norm[:, 0]], axis=-1
        )
        mesh = trimesh.Trimesh(
            vertices=verts_gltf,
            faces=faces[:, [0, 2, 1]],
            vertex_colors=rgba,
            process=False,
        )
        if len(mesh.vertices) > 0:
            mesh.vertices -= mesh.centroid

        return {
            "mesh": mesh,
            "stage1_cutout_b64": _encode_png_b64(pil_cutout),
            "stage2_depth_b64": _encode_png_b64(pil_512),
            "texture_res": f"{grid_res}³ vertex-color",
        }
