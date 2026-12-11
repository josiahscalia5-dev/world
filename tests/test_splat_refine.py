"""Differentiable CPU splat renderer and photometric refinement (orbis/render/, Claude Duet round 5)."""

from types import SimpleNamespace

import numpy as np
import torch

from orbis.camera import Camera, look_at
from orbis.geometry.gaussians import GaussianCloud
from orbis.geometry.raster import render_gaussians
from orbis.render.refine import RefineConfig, refine_splats, score_views
from orbis.render.splat_torch import render, render_cloud


def _cloud(n=1500, seed=0, colors=None):
    rng = np.random.default_rng(seed)
    q = rng.normal(size=(n, 4)).astype(np.float32)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    return GaussianCloud(
        means=rng.uniform([-1, -0.8, 3.5], [1, 0.8, 4.5], (n, 3)).astype(np.float32),
        scales=rng.uniform(0.02, 0.05, (n, 3)).astype(np.float32), quats=q,
        opacities=rng.uniform(0.5, 1.0, n).astype(np.float32),
        colors=(rng.uniform(0, 1, (n, 3)) if colors is None else colors).astype(np.float32),
        view_id=np.zeros(n, np.int32), pix=np.zeros(n, np.int64), label=np.zeros(n, np.int16))


def _cam(x, w=64, h=48):
    return Camera.from_fov(60.0, w, h, look_at(np.array([x, 0.0, 0.0]), np.array([0.0, 0.0, 4.0])))


def test_matches_the_numba_renderer():
    g = _cloud()
    cam = _cam(0.1, 96, 72)
    a, _, aa = render_gaussians(g, cam)
    b, ba = render_cloud(g, cam)
    assert np.abs(a - b).mean() < 1e-4 and np.abs(a - b).max() < 0.02
    assert np.abs(aa - ba).max() < 0.02


def test_gradients_reach_every_parameter():
    g = _cloud(300)
    cam = _cam(0.0)
    t = lambda a: torch.as_tensor(a, dtype=torch.float64).requires_grad_(True)
    ps = [t(g.means), t(g.quats), t(g.scales), t(g.opacities), t(g.colors)]
    rgb, acc = render(*ps, torch.as_tensor(cam.K), torch.as_tensor(cam.w2c), cam.width, cam.height)
    (rgb.sum() + acc.sum()).backward()
    for p in ps:
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0


def test_refinement_recovers_colours_and_is_checked_on_held_out_views():
    truth = _cloud(800, seed=1)
    views = [SimpleNamespace(camera=_cam(x), image=render_gaussians(truth, _cam(x))[0]) for x in (-0.4, -0.15, 0.15, 0.4)]
    hold = [SimpleNamespace(camera=_cam(0.0), image=render_gaussians(truth, _cam(0.0))[0])]
    noisy = truth.subset(slice(None))
    noisy.colors = np.clip(truth.colors + np.random.default_rng(2).normal(0, 0.25, truth.colors.shape), 0, 1).astype(np.float32)
    before = score_views(noisy, hold)
    out, rep = refine_splats(noisy, views, hold, RefineConfig(iters=60, scale=1.0, exposure=False), log=None)
    assert rep["kept"] and rep["holdout_after"]["psnr"] > before["psnr"] + 2.0
    assert np.abs(out.colors - truth.colors).mean() < np.abs(noisy.colors - truth.colors).mean()
    assert np.allclose(out.means, noisy.means)  # positions fixed by default
    assert noisy.colors is not out.colors       # the input cloud is not modified


def test_refinement_that_does_not_help_is_discarded():
    truth = _cloud(400, seed=3)
    views = [SimpleNamespace(camera=_cam(x), image=render_gaussians(truth, _cam(x))[0]) for x in (-0.3, 0.3)]
    # held-out "photo" that disagrees with the training photos: no honest gain possible
    hold = [SimpleNamespace(camera=_cam(0.0), image=np.zeros((48, 64, 3), np.float32))]
    out, rep = refine_splats(truth, views, hold, RefineConfig(iters=10, scale=1.0, min_gain_db=0.5), log=None)
    assert not rep["kept"] and out is truth



def test_overlay_pixels_are_not_learned():
    """A static overlay (HUD) that no photo trusts is left out, so it is not painted onto the scene behind it."""
    from orbis.render.refine import untrusted_mask

    truth = _cloud(800, seed=4)
    hud = np.zeros((48, 64), bool)
    hud[:20, :32] = True

    def view(x):
        img = render_gaussians(truth, _cam(x))[0].copy()
        img[hud] = 1.0  # white HUD panel
        return SimpleNamespace(camera=_cam(x), image=img, valid=~hud)

    views = [view(x) for x in (-0.2, -0.1, 0.1, 0.2)]
    hold = [view(0.0)]
    assert untrusted_mask(views).sum() == hud.sum()
    behind = np.ones(len(truth), bool)  # splats that land inside the HUD in every training photo
    for v in views:
        uv, z = v.camera.project(truth.means)
        u, w = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
        ok = (z > 0) & (u >= 0) & (u < 64) & (w >= 0) & (w < 48)
        inside = np.zeros(len(truth), bool)
        inside[ok] = hud[w[ok], u[ok]]
        behind &= inside
    assert behind.sum() > 5
    cfg = dict(iters=80, scale=1.0, exposure=False, min_gain_db=-99)
    on, rep = refine_splats(truth, views, hold, RefineConfig(**cfg), log=None)
    off, _ = refine_splats(truth, views, hold, RefineConfig(ignore_untrusted=False, **cfg), log=None)
    assert rep["ignored_share"] > 0.05
    drift = lambda g: float(np.abs(g.colors[behind] - truth.colors[behind]).mean())
    assert drift(on) < 0.02 < drift(off)
