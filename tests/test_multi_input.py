"""Routing of every request kind (orbis/pipelines/multi_input.py)."""

import numpy as np
import pytest

from orbis.pipelines import multi_input as mi
from orbis.world import World


def test_kinds():
    img = np.zeros((8, 8, 3), np.uint8)
    assert mi.WorldRequest(text="a forest").kind() == "text"
    assert mi.WorldRequest(images=[img], text="make it night").kind() == "image"
    assert mi.WorldRequest(images=[img, img]).kind() == "multi-image"
    assert mi.WorldRequest(video="clip.mp4", text="x").kind() == "video"
    with pytest.raises(ValueError):
        mi.WorldRequest().kind()


def test_image_request_goes_through_the_region_agent(monkeypatch):
    seen = {}

    def fake_image_to_world(image, models, s, prompt="", **kw):
        seen["models"], seen["prompt"] = models, prompt
        return World({"mode": "image-to-world"}), None

    monkeypatch.setattr("orbis.pipelines.generate.image_to_world", fake_image_to_world)
    w = mi.generate_world(mi.WorldRequest(images=[np.zeros((8, 8, 3), np.uint8)], text="warmer light"), object())
    assert type(seen["models"]).__name__ == "RegionCorrectingModels" and seen["prompt"] == "warmer light"
    assert w.meta["request"]["kind"] == "image" and w.meta["corrections"] == []


def test_several_photos_use_every_photo(monkeypatch):
    seen = {}

    def fake_video_to_world(src, models, s, max_frames=24, frames=None, prep=None, holdout_every=6, **kw):
        seen.update(n=len(frames), max_frames=max_frames, keyframes=prep.keyframes, holdout=holdout_every)
        return World({"mode": "video-to-world"})

    monkeypatch.setattr("orbis.pipelines.video.video_to_world", fake_video_to_world)
    imgs = [np.zeros((8, 8, 3), np.uint8)] * 3
    w = mi.generate_world(mi.WorldRequest(images=imgs, text="the courtyard"), object())
    assert seen == {"n": 3, "max_frames": 3, "keyframes": False, "holdout": 0}
    assert w.meta["prompt"] == "the courtyard" and w.meta["request"]["images"] == 3
