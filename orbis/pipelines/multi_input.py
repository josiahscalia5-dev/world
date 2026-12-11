"""One entry point for every kind of request: text, one image, a video, several photos, each with or without written
instructions, and with the correction agents applied before the world is delivered. Written by Claude Duet
(second account) on ``duet/correction-agent``.

``generate_world(request, models, settings)`` routes a ``WorldRequest`` to the pipeline that already exists for it:

| request                                   | pipeline                                                     |
|-------------------------------------------|--------------------------------------------------------------|
| text only                                 | ``generate.text_to_world``                                   |
| one image (+ text)                        | ``generate.image_to_world``; the text steers the planner and the inpainter that fills unseen areas |
| a video (+ text)                          | ``video.video_to_world``; the text is stored and steers later expansion |
| several photos of one place (+ text)      | ``video.video_to_world`` with the photos as frames, keyframe selection and held-out frames off (every photo is fused; SfM, then the rotation and optical-flow trackers place them). Untested end to end on real photo sets so far |

``correct`` chooses the depth correction for image requests: ``"region"`` (default; ``orbis.agents.region_correction``),
``"photo"`` (``orbis.agents.image_correction``) or ``"off"``. The agents' reports go into
``world.meta["corrections"]`` so a viewer and the assistant can say what was changed and what was left alone. Video
and multi-photo worlds are fused from many depth maps already and do not use the agents yet.

Nothing here changes the existing pipelines, the CLI, the engine service or the assistant (Claude Code's files);
integration notes for them are in docs/COORDINATION.md.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class WorldRequest:
    text: str = ""
    images: list = field(default_factory=list)      # numpy RGB uint8 arrays
    video: str | None = None                        # path to a video file or a folder of frames
    expand_steps: int | None = None
    max_frames: int = 24
    seed: int = 0
    correct: str = "region"                         # "region", "photo" or "off"

    def kind(self) -> str:
        if self.video:
            return "video"
        if len(self.images) > 1:
            return "multi-image"
        if len(self.images) == 1:
            return "image"
        if self.text.strip():
            return "text"
        raise ValueError("a request needs text, an image, several images or a video")


def _wrap(models, settings, how: str):
    if how == "region":
        from ..agents.region_correction import RegionCorrectingModels
        return RegionCorrectingModels(models, settings)
    if how == "photo":
        from ..agents.image_correction import CorrectingModels
        return CorrectingModels(models, settings)
    if how == "off":
        return None
    raise ValueError(f"correct must be 'region', 'photo' or 'off', not {how!r}")


def generate_world(req: WorldRequest, models, settings=None, log=print, stage=None):
    """Returns the World. ``world.meta`` records the request kind, the text, and the correction reports."""
    from .core import Settings
    s = settings or Settings()
    kind = req.kind()
    if kind == "text":
        from .generate import text_to_world
        world, _ = text_to_world(req.text, models, s, expand_steps=req.expand_steps, seed=req.seed, log=log,
                                 stage=stage)
    elif kind == "image":
        from .generate import image_to_world
        wrapped = _wrap(models, s, req.correct)
        world, _ = image_to_world(np.asarray(req.images[0]), wrapped or models, s, prompt=req.text,
                                  expand_steps=req.expand_steps or 0, seed=req.seed, log=log, stage=stage)
        if wrapped is not None:
            world.meta["corrections"] = wrapped.reports
    else:
        from .video import video_to_world
        from .video_prep import VideoPrep
        if kind == "video":
            world = video_to_world(req.video, models, s, max_frames=req.max_frames, log=log, stage=stage,
                                   prep=VideoPrep())
        else:
            frames = [np.asarray(im) for im in req.images]
            if len({f.shape for f in frames}) != 1:
                raise ValueError("several photos must have the same size (resize them first)")
            # every photo is fused (no held-out frames): with a handful of photos each one is precious
            world = video_to_world("", models, s, max_frames=len(frames), log=log, stage=stage, frames=frames,
                                   holdout_every=0, prep=VideoPrep(keyframes=False, overlay=False, exposure=True))
    world.meta.setdefault("prompt", req.text)
    world.meta["request"] = {"kind": kind, "text": req.text, "images": len(req.images), "video": bool(req.video),
                             "correct": req.correct if kind == "image" else None}
    return world
