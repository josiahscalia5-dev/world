"""SfM-anchored smooth depth-correction field (STATUS 6.3).

Monocular depth has smooth, low-frequency shape errors that one per-frame scale cannot remove.
The field is fitted in log-depth to the SfM points of a frame and multiplies the depth."""

import numpy as np

from orbis.geometry.align import smooth_correction_field


def _scene(H=120, W=160):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    true = 2.0 + 2.5 * (yy / H) + 0.5 * (xx / W)
    err = 0.12 * np.sin(2.2 * xx / W + 0.4) + 0.08 * (yy / H - 0.5) ** 2 * 4 - 0.05  # smooth log error
    pred = true * np.exp(-err)
    return true, pred


def _samples(true, pred, n, rng, outlier_frac=0.0, noise=0.0):
    H, W = true.shape
    uv = np.stack([rng.uniform(0, W - 1, n), rng.uniform(0, H - 1, n)], 1)
    iu, iv = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
    z = true[iv, iu] * (1 + noise * rng.standard_normal(n))
    bad = rng.random(n) < outlier_frac
    z[bad] *= rng.uniform(0.4, 2.5, bad.sum())
    return uv, np.log(z / pred[iv, iu])


def test_field_removes_smooth_shape_error_despite_outliers():
    rng = np.random.default_rng(0)
    true, pred = _scene()
    uv, r = _samples(true, pred, 300, rng, outlier_frac=0.1, noise=0.005)
    field, info = smooth_correction_field(true.shape, uv, r)
    assert field.shape == true.shape and info["ok"]
    before = np.median(np.abs(pred / true - 1))
    after = np.median(np.abs(pred * np.exp(field) / true - 1))
    assert before > 0.05
    assert after < 0.01, (before, after)
    assert info["n"] == 300 and info["rms_after"] < info["rms_before"]


def test_field_is_flat_when_depth_is_already_right():
    rng = np.random.default_rng(1)
    true, _ = _scene()
    uv, r = _samples(true, true, 200, rng, noise=0.01)
    field, info = smooth_correction_field(true.shape, uv, r)
    assert np.abs(field).max() < 0.02


def test_field_generalizes_to_held_out_points_and_is_bounded():
    rng = np.random.default_rng(2)
    true, pred = _scene()
    uv, r = _samples(true, pred, 400, rng, noise=0.005)
    fit, held = slice(0, 200), slice(200, 400)
    field, _ = smooth_correction_field(true.shape, uv[fit], r[fit], max_abs=0.4)
    iu, iv = np.round(uv[held, 0]).astype(int), np.round(uv[held, 1]).astype(int)
    assert np.median(np.abs(field[iv, iu] - r[held])) < 0.01
    assert np.abs(field).max() <= 0.4 + 1e-9


def test_video_correction_with_colmap_pixel_centres_leaves_invalid_pixels():
    from orbis.pipelines.video import correct_depth_with_sparse
    rng = np.random.default_rng(4)
    true, pred = _scene()
    H, W = true.shape
    iu, iv = rng.integers(0, W, 300), rng.integers(0, H, 300)
    uv = np.stack([iu + 0.5, iv + 0.5], 1)  # COLMAP convention: pixel centres at +0.5
    valid = np.ones((H, W), bool)
    valid[:10] = False
    out, info = correct_depth_with_sparse(pred.astype(np.float32), valid, uv, true[iv, iu])
    assert info["ok"] and info["n"] == int(valid[iv, iu].sum())
    assert np.median(np.abs(out[valid] / true[valid] - 1)) < 0.01
    assert np.array_equal(out[~valid], pred.astype(np.float32)[~valid])


def test_too_few_points_is_a_no_op():
    rng = np.random.default_rng(3)
    true, pred = _scene()
    uv, r = _samples(true, pred, 8, rng)
    field, info = smooth_correction_field(true.shape, uv, r)
    assert not info["ok"] and np.all(field == 0)


def test_video_depth_field_is_opt_in_until_it_beats_the_baseline():
    # Measured 2026-12-10 (STATUS 5c): with the field on, depth AbsRel improved (0.052 -> 0.045) but
    # held-out splat PSNR fell 28.3 -> 23.8 dB and 24 % of Gaussians were lost, because per-frame
    # fields extrapolate differently where a frame has no SfM points and the multi-view filter then
    # drops those pixels. The pipeline default stays the measured per-frame scale until fixed.
    import inspect
    from orbis.pipelines.video import video_to_world
    assert inspect.signature(video_to_world).parameters["depth_field"].default is False
