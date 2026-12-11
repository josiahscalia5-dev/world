"""Photometric refinement of a splat world against its own photos (Claude Duet, round 5).

The splats of an image or video world are lifted once from depth and colour and never compared with the photos
again, so blur, exposure differences and slightly wrong sizes stay baked in. ``refine_splats`` optimises colour,
opacity, size and (optionally, by a small bounded amount) position with a differentiable CPU renderer
(``orbis.render.splat_torch``) so renders of the training cameras match the photos.

Safety rules, so refinement can never make a world worse without saying so:
- training uses only the captured views; the score uses held-out views it never saw (the world's ``holdout``
  views, or every 5th captured view when there are none) rendered with the production numba renderer;
- the result is kept only if held-out PSNR rises by at least ``min_gain_db`` and SSIM does not fall by more than
  0.002; otherwise the original splats are returned untouched and the report says why;
- positions move at most ``max_shift`` times the splat's own size, so the geometry (and depth accuracy) holds;
- each training view gets its own colour gain and offset (exposure), learned and then thrown away, so one
  frame's exposure is not baked into the splats.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import cv2
import numpy as np
import torch

from ..geometry.raster import render_gaussians
from .splat_torch import render


@dataclass
class RefineConfig:
    iters: int = 300
    scale: float = 0.5  # training resolution relative to the photos
    lr_color: float = 0.01
    lr_opacity: float = 0.03
    lr_scale: float = 0.005
    lr_mean: float = 0.0  # 0 = positions fixed
    max_shift: float = 0.5  # max position change, in units of the splat's mean scale
    ssim_weight: float = 0.2
    exposure: bool = True
    max_radius: int = 12
    min_gain_db: float = 0.05
    seed: int = 0
    time_budget_s: float | None = None
    params: tuple = field(default_factory=lambda: ("colors", "opacities", "scales"))
    # Pixels that no training photo trusts (View.valid false in every one: static overlays such as a HUD, logo or
    # letterbox, and permanent sky) are left out of the loss and of the held-out score, so the refiner never
    # learns to paint an overlay onto the scene behind it.
    ignore_untrusted: bool = True


def untrusted_mask(views) -> np.ndarray | None:
    """(H, W) bool, True where no view's ``valid`` is set; None when the views carry no masks or differ in size."""
    masks = [np.asarray(v.valid, bool) for v in views if getattr(v, "valid", None) is not None]
    if not masks or len({m.shape for m in masks}) != 1:
        return None
    m = ~np.logical_or.reduce(masks)
    return m if 0 < m.mean() < 0.9 else None


def _gauss_window(size=11, sigma=1.5):
    x = torch.arange(size, dtype=torch.float64) - size // 2
    g = torch.exp(-x ** 2 / (2 * sigma ** 2))
    g = g / g.sum()
    return (g[:, None] * g[None, :])[None, None]


_WIN = None


def ssim_torch(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """SSIM of two (H,W,3) images in [0,1], mean over channels (Gaussian window 11, sigma 1.5)."""
    global _WIN
    if _WIN is None:
        _WIN = _gauss_window()
    w = _WIN.to(a.dtype).expand(3, 1, 11, 11)
    x = a.permute(2, 0, 1)[None]
    y = b.permute(2, 0, 1)[None]
    f = lambda t: torch.nn.functional.conv2d(t, w, padding=5, groups=3)
    mx, my = f(x), f(y)
    sxx = f(x * x) - mx * mx
    syy = f(y * y) - my * my
    sxy = f(x * y) - mx * my
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    s = ((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx * mx + my * my + c1) * (sxx + syy + c2))
    return s.mean()


def score_views(g, views, ignore: np.ndarray | None = None) -> dict:
    """Held-out score with the production renderer: mean PSNR / SSIM / coverage over ``views``. ``ignore``
    (H, W bool, optional) leaves those pixels out of PSNR and SSIM."""
    from skimage.metrics import structural_similarity

    ps, ss, cov = [], [], []
    for v in views:
        rgb, _, a = render_gaussians(g, v.camera)
        ref = np.asarray(v.image, np.float32)
        if ref.max() > 1.5:
            ref = ref / 255.0
        keep = None if ignore is None or ignore.shape != ref.shape[:2] else ~ignore
        err = (rgb - ref) ** 2
        mse = float(err[keep].mean()) if keep is not None else float(err.mean())
        ps.append(10 * np.log10(1.0 / max(mse, 1e-12)))
        if keep is not None:
            _, smap = structural_similarity(rgb, ref, channel_axis=2, data_range=1.0, full=True)
            ss.append(float(smap.mean(2)[keep].mean()))
        else:
            ss.append(structural_similarity(rgb, ref, channel_axis=2, data_range=1.0))
        cov.append(float((a > 0.5).mean()))
    return {"psnr": round(float(np.mean(ps)), 3), "ssim": round(float(np.mean(ss)), 4),
            "coverage": round(float(np.mean(cov)), 4), "n": len(views)}


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def refine_splats(g, train_views, holdout_views=None, cfg: RefineConfig | None = None, log=print):
    """Return (new GaussianCloud, report). ``train_views`` / ``holdout_views``: objects with ``camera`` (orbis
    Camera) and ``image`` (H,W,3 uint8 or 0-1 float). The input cloud is never modified."""
    cfg = cfg or RefineConfig()
    t0 = time.time()
    train = list(train_views)
    hold = list(holdout_views or [])
    if not hold:
        hold = train[2::5]
        train = [v for k, v in enumerate(train) if k % 5 != 2] or train
    rep = {"config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.__dict__.items()},
           "n_splats": len(g), "n_train": len(train), "n_holdout": len(hold)}
    if len(g) == 0 or not train:
        rep.update(kept=False, reason="nothing to refine")
        return g, rep
    ign = untrusted_mask(train) if cfg.ignore_untrusted else None
    rep["ignored_share"] = round(float(ign.mean()), 4) if ign is not None else 0.0
    before = score_views(g, hold, ign) if hold else None
    rep["holdout_before"] = before
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    dt = torch.float32
    T = lambda a: torch.as_tensor(np.asarray(a), dtype=dt)
    means0 = T(g.means)
    quats = T(g.quats)
    base_scale = T(g.scales).clamp_min(1e-6)
    p_color = T(_logit(np.clip(g.colors, 0, 1))).requires_grad_("colors" in cfg.params)
    p_op = T(_logit(g.opacities)).requires_grad_("opacities" in cfg.params)
    p_ls = torch.zeros_like(base_scale).requires_grad_("scales" in cfg.params)
    p_dm = torch.zeros_like(means0).requires_grad_(cfg.lr_mean > 0)
    step_len = base_scale.mean(1, keepdim=True) * cfg.max_shift
    groups = []
    if "colors" in cfg.params:
        groups.append({"params": [p_color], "lr": cfg.lr_color * 4})  # logit space: ~lr in colour near 0.5
    if "opacities" in cfg.params:
        groups.append({"params": [p_op], "lr": cfg.lr_opacity * 4})
    if "scales" in cfg.params:
        groups.append({"params": [p_ls], "lr": cfg.lr_scale * 20})
    if cfg.lr_mean > 0:
        groups.append({"params": [p_dm], "lr": cfg.lr_mean})
    # training targets at reduced resolution
    tv = []
    for v in train:
        cam = v.camera
        w, h = max(8, int(round(cam.width * cfg.scale))), max(8, int(round(cam.height * cfg.scale)))
        c2 = cam.resized(w, h)
        im = np.asarray(v.image, np.float32)
        if im.max() > 1.5:
            im = im / 255.0
        im = cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA)
        if ign is not None and ign.shape == (cam.height, cam.width):
            wt = cv2.resize((~ign).astype(np.float32), (w, h), interpolation=cv2.INTER_AREA) > 0.999
        else:
            wt = np.ones((h, w), bool)
        tv.append((T(c2.K), T(c2.w2c), w, h, T(im), T(wt)[..., None]))
    gain = torch.ones(len(tv), 3, dtype=dt, requires_grad=cfg.exposure)
    bias = torch.zeros(len(tv), 3, dtype=dt, requires_grad=cfg.exposure)
    if cfg.exposure:
        groups.append({"params": [gain, bias], "lr": 0.002})
    opt = torch.optim.Adam(groups)
    losses = []
    it = 0
    for it in range(cfg.iters):
        if cfg.time_budget_s and time.time() - t0 > cfg.time_budget_s:
            break
        k = int(rng.integers(len(tv)))
        K, w2c, w, h, ref, wt = tv[k]
        means = means0 + torch.tanh(p_dm) * step_len if cfg.lr_mean > 0 else means0
        rgb, _ = render(means, quats, base_scale * torch.exp(p_ls), torch.sigmoid(p_op), torch.sigmoid(p_color),
                        K, w2c, w, h, max_radius=cfg.max_radius)
        if cfg.exposure:
            rgb = rgb * gain[k] + bias[k]
        if not bool(wt.all()):  # overlay pixels: show the model its own render there, so they add no gradient
            ref = torch.where(wt > 0.5, ref, rgb.detach())
        loss = (1 - cfg.ssim_weight) * ((rgb - ref).abs() * wt).sum() / (wt.sum() * 3).clamp_min(1)
        if cfg.ssim_weight > 0:
            loss = loss + cfg.ssim_weight * (1 - ssim_torch(rgb, ref))
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            p_ls.clamp_(-1.0, 1.0)  # sizes stay within e^-1 .. e^1 of the lifted size
        losses.append(float(loss.detach()))
        if log and (it % 50 == 0 or it == cfg.iters - 1):
            log(f"[refine] iter {it} loss {np.mean(losses[-50:]):.4f} ({time.time() - t0:.0f}s)")
    out = g.subset(slice(None))
    with torch.no_grad():
        out.colors = torch.sigmoid(p_color).numpy().astype(np.float32)
        out.opacities = torch.sigmoid(p_op).numpy().astype(np.float32)
        out.scales = (base_scale * torch.exp(p_ls)).numpy().astype(np.float32)
        if cfg.lr_mean > 0:
            out.means = (means0 + torch.tanh(p_dm) * step_len).numpy().astype(np.float32)
            rep["mean_shift_m"] = float((torch.tanh(p_dm) * step_len).norm(dim=1).mean())
    rep["iters_run"] = it + 1
    rep["loss_first"] = round(float(np.mean(losses[:10])), 5) if losses else None
    rep["loss_last"] = round(float(np.mean(losses[-10:])), 5) if losses else None
    if hold:
        after = score_views(out, hold, ign)
        rep["holdout_after"] = after
        gain_db = after["psnr"] - before["psnr"]
        ok = gain_db >= cfg.min_gain_db and after["ssim"] >= before["ssim"] - 0.002
        rep["kept"] = bool(ok)
        rep["reason"] = (f"held-out PSNR {before['psnr']:.2f} -> {after['psnr']:.2f} dB, "
                         f"SSIM {before['ssim']:.4f} -> {after['ssim']:.4f}")
    else:
        rep["kept"] = True
        rep["reason"] = "no held-out view to check against"
    rep["seconds"] = round(time.time() - t0, 1)
    if log:
        log(f"[refine] {'kept' if rep['kept'] else 'discarded'}: {rep['reason']} ({rep['seconds']}s)")
    return (out if rep["kept"] else g), rep
