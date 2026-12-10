"""Request models for the engine service, validated with pydantic.

Every job request carries a ``type``. ``parse_job`` turns a JSON body into the matching model, or raises
``pydantic.ValidationError`` with one entry per problem.
"""

from __future__ import annotations

from typing import Annotated, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator

ID_PATTERN = r"^[a-z]_[0-9]{8}_[0-9]{6}_[0-9a-f]{6}$"
EXPORT_FORMATS = ("ply", "splat", "glb", "godot", "camera", "viewer", "panorama", "web")
DEFAULT_EXPORT_FORMATS = EXPORT_FORMATS
ExportFormat = Literal["ply", "splat", "glb", "godot", "camera", "viewer", "panorama", "web"]

GENERATION = {"text2world", "image2world", "video2world", "expand"}
WORLD_CREATING = GENERATION | {"edit"}
IN_PLACE = {"export", "evaluate", "render_path"}


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class _NewWorld(_Model):
    title: str | None = Field(None, max_length=200, description="Library title. Default: the prompt or the file name.")
    evaluate: bool = Field(True, description="Run the QC metrics and the quality gate after generation.")
    export: bool = Field(True, description="Write the exports (GLB, PLY, .splat, Godot scene, panorama, web viewers).")
    export_formats: list[ExportFormat] | None = Field(None, description="Only these export formats. Default: all.")
    postprocess: bool = Field(True, description="Afterwards: lighting estimate and lit GLB, navigation grid and a .orbisworld bundle (orbis.postprocess). Never fails the job.")


class Text2WorldJob(_NewWorld):
    type: Literal["text2world"]
    prompt: str = Field(min_length=3, max_length=2000)
    steps: int | None = Field(None, ge=0, le=80, description="Expansion steps. Default: the engine's default (6).")
    seed: int = 0
    complete: bool = Field(True, description="Complete coverage (ring, floor, ceiling, walk-in, QC repair) instead "
                                             "of greedy next-best-view expansion.")


class Image2WorldJob(_NewWorld):
    type: Literal["image2world"]
    upload_id: str = Field(pattern=ID_PATTERN)
    prompt: str = Field("", max_length=2000, description="Optional description; also sets interior/exterior.")
    steps: int = Field(0, ge=0, le=80, description="0 lifts the photo only. Above 0 expands beyond it, which needs "
                                                   "the inpainting model.")
    seed: int = 0
    complete: bool = True


class Video2WorldJob(_NewWorld):
    type: Literal["video2world"]
    upload_id: str = Field(pattern=ID_PATTERN)
    frames: int = Field(24, ge=4, le=200)
    prep: bool = Field(True, description="Frame preparation: keyframes, HUD and letterbox masks, exposure.")
    seed: int = 0


class ExpandJob(_NewWorld):
    type: Literal["expand"]
    world_id: str = Field(pattern=ID_PATTERN)
    steps: int = Field(4, ge=1, le=80)
    seed: int = 0
    complete: bool = True


class EditJob(_Model):
    type: Literal["edit"]
    world_id: str = Field(pattern=ID_PATTERN)
    op: Literal["remove", "move", "recolor", "regenerate"]
    select: str | None = Field(None, min_length=1, max_length=200,
                               description="Text query such as 'sofa'. Uses the CLIPSeg model.")
    box: list[float] | None = Field(None, min_length=6, max_length=6,
                                    description="xmin ymin zmin xmax ymax zmax in the world frame (x right, y down, "
                                                "z forward, metres). Needs no model.")
    translate: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0], min_length=3, max_length=3)
    rgb: list[float] | None = Field(None, min_length=3, max_length=3, description="Tint colour, each 0..1.")
    prompt: str = Field("", max_length=2000, description="What to put back, for regenerate.")
    seed: int = 0
    title: str | None = Field(None, max_length=200)
    export: bool = True
    export_formats: list[ExportFormat] | None = None
    postprocess: bool = True

    @model_validator(mode="after")
    def _check(self):
        if not self.select and self.box is None:
            raise ValueError("an edit needs 'select' (a text query) or 'box'")
        if self.box is not None and any(self.box[i] > self.box[i + 3] for i in range(3)):
            raise ValueError("box must be [xmin, ymin, zmin, xmax, ymax, zmax] with each min <= max")
        if self.rgb is not None and any(not 0.0 <= c <= 1.0 for c in self.rgb):
            raise ValueError("rgb components must be between 0 and 1")
        return self


class ExportJob(_Model):
    type: Literal["export"]
    world_id: str = Field(pattern=ID_PATTERN)
    formats: list[ExportFormat] = Field(default_factory=lambda: list(DEFAULT_EXPORT_FORMATS), min_length=1)
    postprocess: bool = True


class EvaluateJob(_Model):
    type: Literal["evaluate"]
    world_id: str = Field(pattern=ID_PATTERN)
    prompt: str = Field("", max_length=2000)


class RenderPathJob(_Model):
    type: Literal["render_path"]
    world_id: str = Field(pattern=ID_PATTERN)
    path: Literal["look-around", "orbit", "dolly"] = "look-around"
    frames: int = Field(72, ge=2, le=1440)
    fps: int = Field(24, ge=1, le=60)
    yaw_span: float = Field(90.0, gt=0, le=360)
    distance: float = Field(0.5, ge=0, le=50)


JOB_MODELS = (Text2WorldJob, Image2WorldJob, Video2WorldJob, ExpandJob, EditJob, ExportJob, EvaluateJob,
              RenderPathJob)
JobRequest = Annotated[Union[JOB_MODELS], Field(discriminator="type")]
JOB_ADAPTER = TypeAdapter(JobRequest)


class WorldPatch(_Model):
    title: str | None = Field(None, min_length=1, max_length=200)
    tags: list[Annotated[str, Field(min_length=1, max_length=40)]] | None = Field(None, max_length=20)


class WorldImport(_Model):
    path: str | None = Field(None, min_length=1, max_length=1000,
                             description="On the server machine: a saved world folder (it holds world.json), a "
                                         "job folder that holds world/, or a .orbisworld bundle file.")
    upload_id: str | None = Field(None, pattern=ID_PATTERN, description="An uploaded .orbisworld bundle.")
    title: str | None = Field(None, max_length=200)

    @model_validator(mode="after")
    def _one_source(self):
        if (self.path is None) == (self.upload_id is None):
            raise ValueError("give exactly one of 'path' or 'upload_id'")
        return self


class AssistantRequest(_Model):
    message: str = Field(min_length=1, max_length=4000)
    session_id: str | None = Field(None, pattern=r"^[A-Za-z0-9_-]{1,64}$")
    upload_id: str | None = Field(None, pattern=ID_PATTERN)
    confirm: bool = Field(False, description="Confirm the action the assistant proposed in its last reply.")


def parse_job(data) -> BaseModel:
    """Validate a job request (a dict or an existing model) and return the typed model."""
    if isinstance(data, BaseModel):
        return data
    return JOB_ADAPTER.validate_python(data)
