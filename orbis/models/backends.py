"""Built-in local backends. Every one of them is free and commercially usable
(see docs/AUDIT.md for license evidence). Adding a stronger model = one class + one card.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image

from ..registry import REGISTRY, ModelCard


def _torch_dtype(device: str, dtype: str):
    if dtype == "float32":
        return torch.float32
    if device == "cuda":
        return torch.float16
    if dtype in ("bfloat16", "auto"):
        from ..hardware import detect
        return torch.bfloat16 if (dtype == "bfloat16" or detect(device).bf16_cpu) else torch.float32
    return torch.float32


# ---------------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------------
@dataclass
class GeometryResult:
    depth: np.ndarray  # (H,W) camera z-depth; inf/nan where invalid
    valid: np.ndarray  # (H,W) bool
    K: np.ndarray  # (3,3) pixel intrinsics
    normals: np.ndarray | None  # (H,W,3) camera-frame normals (OpenCV)
    metric: bool


class MoGeGeometry:
    """MoGe-2: metric point map + intrinsics + normals + validity mask. Code MIT; weights CC BY-NC-SA 4.0
    (non-commercial), so the registry marks it commercial="no"."""

    def __init__(self, repo: str, device="cpu", dtype="auto"):
        from moge.model.v2 import MoGeModel
        self.device = device
        self.model = MoGeModel.from_pretrained(repo).to(device).eval()

    @torch.inference_mode()
    def __call__(self, image: np.ndarray, fov_x: float | None = None, resolution_level: int = 7) -> GeometryResult:
        H, W = image.shape[:2]
        x = torch.tensor(image / 255.0, dtype=torch.float32, device=self.device).permute(2, 0, 1)
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = self.model.infer(x, fov_x=fov_x, resolution_level=resolution_level, use_fp16=(self.device == "cuda"))
        K = out["intrinsics"].float().cpu().numpy().astype(np.float64)
        K[0] *= W
        K[1] *= H
        depth = out["depth"].float().cpu().numpy()
        valid = out["mask"].cpu().numpy().astype(bool) & np.isfinite(depth) & (depth > 0)
        n = out.get("normal")
        return GeometryResult(np.where(valid, depth, np.inf), valid, K, None if n is None else n.float().cpu().numpy(), True)


class DepthAnythingV2Small:
    """Depth Anything V2 Small (Apache-2.0): fast relative (affine-invariant) disparity."""

    def __init__(self, device="cpu", dtype="auto"):
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        rid = "depth-anything/Depth-Anything-V2-Small-hf"
        self.proc = AutoImageProcessor.from_pretrained(rid)
        self.model = AutoModelForDepthEstimation.from_pretrained(rid).to(device).eval()
        self.device = device

    @torch.inference_mode()
    def __call__(self, image: np.ndarray, fov_x: float | None = None, **_) -> GeometryResult:
        H, W = image.shape[:2]
        inp = self.proc(images=Image.fromarray(image), return_tensors="pt").to(self.device)
        disp = self.model(**inp).predicted_depth[None]
        disp = torch.nn.functional.interpolate(disp, size=(H, W), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
        # Relative output: depth up to an unknown affine transform of disparity. We return
        # 1/disparity normalised to median 1; callers must align it to reference geometry.
        # Sky and far haze come out with disparity near zero. Floor it at 2% of the near
        # disparity (far side capped at 50x the near depth) and take the median over the
        # pixels above that floor: when sky filled over half the frame, the plain median
        # was a sky value and the whole street collapsed onto the camera (Duet).
        floor = max(0.02 * float(np.percentile(disp, 99)), 1e-6)
        solid = disp > floor
        depth = 1.0 / np.maximum(disp, floor)
        depth /= np.median(depth[solid]) if solid.any() else np.median(depth)
        fx = 0.5 * W / np.tan(np.radians(fov_x or 60.0) / 2)
        K = np.array([[fx, 0, W / 2], [0, fx, H / 2], [0, 0, 1.0]])
        return GeometryResult(depth.astype(np.float32), np.ones((H, W), bool), K, None, False)


REGISTRY.register(ModelCard(
    # Weights: CC BY-NC-SA 4.0 (Hugging Face model card and the MoGe README, checked 2026-12-11; only the code is MIT),
    # so not cleared for commercial use. Commercial mode falls back to depth-anything-v2-small (Apache-2.0).
    name="moge2-vits", task="geometry", source="Ruicheng/moge-2-vits-normal", license="CC-BY-NC-SA-4.0",
    commercial="no",
    params_m=35.1, ram_gb=0.6, priority=10, est_seconds_cpu=5.5, est_seconds_gpu=0.3,
    tags=("metric", "intrinsics", "normals")), lambda device, dtype: MoGeGeometry("Ruicheng/moge-2-vits-normal", device, dtype))
REGISTRY.register(ModelCard(
    name="moge2-vitl", task="geometry", source="Ruicheng/moge-2-vitl-normal", license="CC-BY-NC-SA-4.0",
    commercial="no",
    params_m=331, ram_gb=2.5, devices=("cuda",), priority=20, est_seconds_cpu=40, est_seconds_gpu=0.5,
    tags=("metric", "intrinsics", "normals")), lambda device, dtype: MoGeGeometry("Ruicheng/moge-2-vitl-normal", device, dtype))
REGISTRY.register(ModelCard(
    name="depth-anything-v2-small", task="geometry", source="depth-anything/Depth-Anything-V2-Small-hf",
    license="Apache-2.0", commercial="yes", params_m=24.8, ram_gb=0.4, priority=1, est_seconds_cpu=0.3,
    tags=("relative",)), lambda device, dtype: DepthAnythingV2Small(device, dtype))


# ---------------------------------------------------------------------------------
# Image generation / inpainting (Stable Diffusion 1.5 family + LCM)
# ---------------------------------------------------------------------------------
class SDText2Image:
    def __init__(self, repo: str, device="cpu", dtype="auto", lcm_lora: str | None = None):
        from diffusers import LCMScheduler, StableDiffusionPipeline
        self.dt = _torch_dtype(device, dtype)
        self.pipe = StableDiffusionPipeline.from_pretrained(repo, torch_dtype=self.dt, safety_checker=None, requires_safety_checker=False)
        if lcm_lora:
            self.pipe.load_lora_weights(lcm_lora)
            self.pipe.fuse_lora()
        self.pipe.scheduler = LCMScheduler.from_config(self.pipe.scheduler.config)
        self.pipe.to(device)
        self.pipe.set_progress_bar_config(disable=True)
        self.device = device

    @torch.inference_mode()
    def __call__(self, prompt: str, negative: str = "", seed: int = 0, width: int = 512, height: int = 512,
                 steps: int = 4, guidance: float = 1.0) -> np.ndarray:
        g = torch.Generator("cpu").manual_seed(seed)
        im = self.pipe(prompt, negative_prompt=negative or None, num_inference_steps=steps, guidance_scale=guidance,
                       width=width, height=height, generator=g).images[0]
        return np.asarray(im.convert("RGB"))


class SDInpaint:
    def __init__(self, repo: str, device="cpu", dtype="auto", lcm_lora: str | None = "latent-consistency/lcm-lora-sdv1-5"):
        from diffusers import LCMScheduler, StableDiffusionInpaintPipeline
        self.dt = _torch_dtype(device, dtype)
        self.pipe = StableDiffusionInpaintPipeline.from_pretrained(repo, torch_dtype=self.dt, safety_checker=None, requires_safety_checker=False)
        if lcm_lora:
            self.pipe.load_lora_weights(lcm_lora)
            self.pipe.fuse_lora()
            self.pipe.scheduler = LCMScheduler.from_config(self.pipe.scheduler.config)
        self.lcm = bool(lcm_lora)
        self.pipe.to(device)
        self.pipe.set_progress_bar_config(disable=True)

    @torch.inference_mode()
    def __call__(self, image: np.ndarray, mask: np.ndarray, prompt: str, negative: str = "", seed: int = 0,
                 steps: int = 6, guidance: float = 1.0, strength: float = 1.0) -> np.ndarray:
        H, W = image.shape[:2]
        g = torch.Generator("cpu").manual_seed(seed)
        im = self.pipe(prompt=prompt, negative_prompt=negative or None, image=Image.fromarray(image),
                       mask_image=Image.fromarray((mask > 0).astype(np.uint8) * 255), width=W, height=H,
                       num_inference_steps=steps, guidance_scale=guidance, strength=strength, generator=g).images[0]
        return np.asarray(im.convert("RGB").resize((W, H), Image.LANCZOS))


REGISTRY.register(ModelCard(
    name="dreamshaper8-lcm", task="text2image", source="Lykon/dreamshaper-8-lcm", license="CreativeML OpenRAIL-M",
    commercial="conditional", conditions="OpenRAIL-M use-based restrictions (Attachment A) must be passed on to users",
    params_m=1066, ram_gb=3.0, priority=10, est_seconds_cpu=8.5, est_seconds_gpu=0.6),
    lambda device, dtype: SDText2Image("Lykon/dreamshaper-8-lcm", device, dtype))
REGISTRY.register(ModelCard(
    name="dreamshaper8-inpaint-lcm", task="inpaint", source="Lykon/dreamshaper-8-inpainting + latent-consistency/lcm-lora-sdv1-5",
    license="CreativeML OpenRAIL-M + OpenRAIL++", commercial="conditional",
    conditions="OpenRAIL use-based restrictions must be passed on to users", params_m=1066, ram_gb=3.0, priority=10,
    est_seconds_cpu=12.0, est_seconds_gpu=0.8),
    lambda device, dtype: SDInpaint("Lykon/dreamshaper-8-inpainting", device, dtype))


# ---------------------------------------------------------------------------------
# Perception: text-prompted segmentation and text-image scoring
# ---------------------------------------------------------------------------------
class ClipSegMasker:
    def __init__(self, device="cpu", dtype="auto"):
        from transformers import CLIPSegForImageSegmentation, CLIPSegProcessor
        rid = "CIDAS/clipseg-rd64-refined"
        self.proc = CLIPSegProcessor.from_pretrained(rid)
        self.model = CLIPSegForImageSegmentation.from_pretrained(rid).to(device).eval()
        self.device = device

    @torch.inference_mode()
    def __call__(self, image: np.ndarray, texts: list[str]) -> np.ndarray:
        H, W = image.shape[:2]
        inp = self.proc(text=texts, images=[Image.fromarray(image)] * len(texts), padding=True, return_tensors="pt").to(self.device)
        logits = self.model(**inp).logits
        if logits.ndim == 2:
            logits = logits[None]
        p = torch.sigmoid(logits)[:, None]
        p = torch.nn.functional.interpolate(p, size=(H, W), mode="bilinear", align_corners=False)[:, 0]
        return p.cpu().numpy()


class SiglipScorer:
    def __init__(self, device="cpu", dtype="auto"):
        from transformers import AutoModel, AutoProcessor
        rid = "google/siglip-base-patch16-224"
        self.proc = AutoProcessor.from_pretrained(rid)
        self.model = AutoModel.from_pretrained(rid).to(device).eval()
        self.device = device

    @torch.inference_mode()
    def __call__(self, images: list[np.ndarray], texts: list[str]) -> np.ndarray:
        """Returns (n_images, n_texts) sigmoid match probabilities (SigLIP's native output)."""
        inp = self.proc(text=texts, images=[Image.fromarray(i) for i in images], padding="max_length",
                        return_tensors="pt").to(self.device)
        out = self.model(**inp)
        return torch.sigmoid(out.logits_per_image).cpu().numpy()

    @torch.inference_mode()
    def image_embed(self, images: list[np.ndarray]) -> np.ndarray:
        inp = self.proc(images=[Image.fromarray(i) for i in images], return_tensors="pt").to(self.device)
        e = self.model.get_image_features(**inp)
        if not torch.is_tensor(e):
            e = e.pooler_output
        return torch.nn.functional.normalize(e, dim=-1).cpu().numpy()


REGISTRY.register(ModelCard(
    name="clipseg-rd64", task="segment", source="CIDAS/clipseg-rd64-refined", license="Apache-2.0", commercial="yes",
    params_m=150.7, ram_gb=0.7, priority=10, est_seconds_cpu=0.5), lambda device, dtype: ClipSegMasker(device, dtype))
REGISTRY.register(ModelCard(
    name="siglip-base", task="score", source="google/siglip-base-patch16-224", license="Apache-2.0", commercial="yes",
    params_m=203, ram_gb=0.9, priority=10, est_seconds_cpu=0.4), lambda device, dtype: SiglipScorer(device, dtype))
