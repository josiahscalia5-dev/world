"""Compares a render of the world with the source image it should match, tile by tile."""

from __future__ import annotations

import numpy as np


def _lin(img: np.ndarray) -> np.ndarray:
    x = np.asarray(img, np.float64)[..., :3]
    return x / 255.0 if np.asarray(img).dtype == np.uint8 else np.clip(x, 0, 1)


def _grad_energy(y: np.ndarray) -> np.ndarray:
    g = np.zeros_like(y)
    g[:, :-1] += np.abs(np.diff(y, axis=1))
    g[:-1, :] += np.abs(np.diff(y, axis=0))
    return g


def _tile_mean(a: np.ndarray, t: int, w: np.ndarray | None = None) -> np.ndarray:
    H, W = a.shape[:2]
    gh, gw = H // t, W // t
    a = a[:gh * t, :gw * t].reshape(gh, t, gw, t, *a.shape[2:])
    if w is None:
        return a.mean((1, 3))
    w = w[:gh * t, :gw * t].reshape(gh, t, gw, t)
    s = w.sum((1, 3))
    num = (a * (w[..., None] if a.ndim == 5 else w)).sum((1, 3))
    return num / np.maximum(s[..., None] if a.ndim == 5 else s, 1e-9)


def _regions(flag: np.ndarray) -> list[tuple[int, int, int, int, int]]:
    """4-connected groups of flagged tiles -> (row0, col0, row1, col1, n_tiles), inclusive."""
    seen = np.zeros_like(flag, bool)
    out = []
    for r0, c0 in zip(*np.nonzero(flag)):
        if seen[r0, c0]:
            continue
        stack, cells = [(r0, c0)], []
        seen[r0, c0] = True
        while stack:
            r, c = stack.pop()
            cells.append((r, c))
            for rr, cc in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
                if 0 <= rr < flag.shape[0] and 0 <= cc < flag.shape[1] and flag[rr, cc] and not seen[rr, cc]:
                    seen[rr, cc] = True
                    stack.append((rr, cc))
        rs, cs = zip(*cells)
        out.append((min(rs), min(cs), max(rs), max(cs), len(cells)))
    return sorted(out, key=lambda x: -x[4])


def compare_views(source, render, coverage=None, mask=None, tile: int = 32, max_regions: int = 8) -> dict:
    """Finds where a render disagrees with its source image and what kind of error it is.

    source, render: (H,W,3) uint8 or float [0,1], same size. coverage: (H,W) bool, pixels the render actually
    drew (alpha > 0.5); defaults to non-black render pixels. mask: (H,W) bool, source pixels to judge (for
    example not sky); defaults to all.
    Per tile it labels: ``missing`` (the world shows nothing where the source has content), ``color`` (right
    structure, shifted colour or exposure), ``blur`` (the render lost the source's detail), ``artifact``
    (edges in the render the source does not have: streaks, ghosts, doubled edges) and ``mismatch`` (large
    error otherwise, usually wrong geometry or misplaced content). Returns PSNR on covered pixels, coverage, a
    0-100 score, per-kind tile shares and the largest problem regions as pixel boxes.
    """
    s, r = _lin(source), _lin(render)
    if s.shape != r.shape:
        raise ValueError(f"source {s.shape} and render {r.shape} differ in size")
    H, W = s.shape[:2]
    t = int(max(4, min(tile, H // 2, W // 2)))
    cov = (r.max(-1) > 1 / 255) if coverage is None else np.asarray(coverage, bool)
    judge = np.ones((H, W), bool) if mask is None else np.asarray(mask, bool)
    ys, yr = s @ [0.2126, 0.7152, 0.0722], r @ [0.2126, 0.7152, 0.0722]
    both = cov & judge
    mse = float(((s - r) ** 2)[both].mean()) if both.any() else float("nan")
    psnr = float(10 * np.log10(1.0 / max(mse, 1e-10))) if both.any() else None

    jt = _tile_mean(judge.astype(float), t)
    ct = _tile_mean(cov.astype(float), t, judge.astype(float))
    err = _tile_mean(np.abs(s - r).mean(-1), t, both.astype(float))
    mean_s, mean_r = _tile_mean(s, t, both.astype(float)), _tile_mean(r, t, both.astype(float))
    gh, gw = H // t, W // t
    sc, rc = s[:gh * t, :gw * t], r[:gh * t, :gw * t]
    up = lambda a: np.repeat(np.repeat(a, t, 0), t, 1)
    # error left after removing each tile's mean colour = structure error
    struct = _tile_mean(np.abs((sc - up(mean_s)) - (rc - up(mean_r))).mean(-1), t, both[:gh * t, :gw * t].astype(float))
    gs, gr = _grad_energy(ys)[:gh * t, :gw * t], _grad_energy(yr)[:gh * t, :gw * t]
    bw = both[:gh * t, :gw * t].astype(float)
    es, er = _tile_mean(gs, t, bw), _tile_mean(gr, t, bw)
    shift = np.abs(mean_s - mean_r).max(-1)

    judged = jt > 0.5
    missing = judged & (ct < 0.5)
    ok = judged & ~missing
    big = err > 0.08
    color = ok & big & (shift > 0.06) & (struct < 0.6 * err)
    blur = ok & ~color & (es > 0.02) & (er < 0.5 * es) & (err > 0.04)
    artifact = ok & ~color & ~blur & (er > 1.8 * es + 0.01) & (err > 0.05)
    mismatch = ok & big & ~color & ~blur & ~artifact
    n = max(int(judged.sum()), 1)
    shares = {k: round(float(v.sum()) / n, 4) for k, v in
              (("missing", missing), ("color", color), ("blur", blur), ("artifact", artifact), ("mismatch", mismatch))}
    bad = sum(shares.values())
    score = round(100.0 * max(0.0, 1.0 - bad) * (min(1.0, max(0.0, (psnr - 12) / 18)) if psnr else 0.0), 1)
    regions = []
    for kind, f in (("missing", missing), ("mismatch", mismatch), ("artifact", artifact), ("blur", blur), ("color", color)):
        for r0, c0, r1, c1, k in _regions(f)[:max_regions]:
            regions.append({"kind": kind, "box_xyxy": [int(c0 * t), int(r0 * t), int((c1 + 1) * t), int((r1 + 1) * t)],
                            "tiles": int(k), "share": round(k / n, 4)})
    regions.sort(key=lambda g: -g["tiles"])
    return {"psnr": None if psnr is None else round(psnr, 2), "coverage": round(float(cov[judge].mean()) if judge.any() else 0.0, 4),
            "tile_px": t, "score": score, "shares": shares, "regions": regions[:max_regions]}
