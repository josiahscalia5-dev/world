"""Job orchestration: plan -> estimate cost -> enforce budget -> run stages -> QC -> export.

Every job writes ``report.json`` with the cost estimate, the measured stage timings,
model provenance (name, source, license), QC metrics and the quality-gate verdict.
"""

from __future__ import annotations

import json
import time
import traceback
import uuid
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from PIL import Image

from .budget import CostEstimate, SpendGuard, StageEstimate, TimingCalibration
from .config import Config
from .hardware import detect
from .models import ModelManager
from .registry import REGISTRY


class Engine:
    def __init__(self, config: Config | None = None, log=print):
        self.cfg = config or Config()
        self.hw = detect(self.cfg.device)
        state = Path(self.cfg.state_dir)
        self.timing = TimingCalibration(state / "timings.json")
        self.guard = SpendGuard(self.cfg.budget, state / "ledger.jsonl")
        self.log = log
        self.models = ModelManager(self.cfg.license, self.hw.device, self.cfg.ram_budget_gb, self.cfg.prefer,
                                   self.cfg.dtype, on_load=self._on_load)
        self._stages: list[dict] = []

    # ---- cost estimation ---------------------------------------------------------------
    def _card_seconds(self, task: str) -> tuple[str, float, float | None, bool]:
        card = self.models.card_for(task)
        base = card.est_seconds_gpu if self.hw.device == "cuda" else card.est_seconds_cpu
        return card.name, self.timing.get(f"call:{card.name}@{self.hw.device}", base), card.usd_per_call, card.paid

    def estimate(self, kind: str, steps: int = 0, frames: int = 0, evaluate: bool = True, export: bool = True) -> CostEstimate:
        est = CostEstimate()

        def add(stage, task, calls, extra=0.0):
            name, sec, usd, paid = self._card_seconds(task)
            loaded = name in self.models._loaded
            load = 0.0 if loaded else self.timing.get(f"load:{name}@{self.hw.device}", 10.0)
            est.stages.append(StageEstimate(stage, name, calls, round(calls * sec + load + extra, 1),
                                            (usd or 0.0) * calls if paid else 0.0, paid))

        if kind == "text2world":
            add("text2image", "text2image", 1)
        if kind in ("text2world", "image2world", "expand"):
            add("geometry", "geometry", 1)
            if steps:
                # one expansion step = render + inpaint + geometry + align + fuse; calibrated
                # from measured runs once available
                gname, gsec, _, _ = self._card_seconds("geometry")
                iname, isec, iusd, ipaid = self._card_seconds("inpaint")
                per = self.timing.get("expand_step_total", gsec + isec + 4.0)
                load = 0.0 if iname in self.models._loaded else self.timing.get(f"load:{iname}@{self.hw.device}", 10.0)
                est.stages.append(StageEstimate("expand", f"{iname}+{gname}", steps, round(steps * per + load, 1),
                                                (iusd or 0.0) * steps if ipaid else 0.0, ipaid))
        if kind == "video2world":
            add("geometry", "geometry", frames)
            est.stages.append(StageEstimate("sfm", "pycolmap", frames, round(self.timing.get("sfm_per_frame", 3.0) * frames, 1)))
            est.stages.append(StageEstimate("fusion", "tsdf", frames, round(self.timing.get("tsdf_per_frame", 1.0) * frames, 1)))
        if evaluate:
            est.stages.append(StageEstimate("qc", "metrics", 1, round(self.timing.get("qc", 15.0), 1)))
        if export:
            est.stages.append(StageEstimate("export", "exporters", 1, round(self.timing.get("export", 30.0), 1)))
        return est

    # ---- stage timing --------------------------------------------------------------------
    def _on_load(self, card, seconds):
        self.timing.record(f"load:{card.name}@{self.hw.device}", seconds)
        self._stages.append({"stage": f"load:{card.name}", "seconds": round(seconds, 2)})

    @contextmanager
    def stage(self, name: str):
        t = time.time()
        try:
            yield
        finally:
            dt = time.time() - t
            self._stages.append({"stage": name, "seconds": round(dt, 2)})
            self.log(f"[stage] {name}: {dt:.1f}s")

    # ---- job runner ----------------------------------------------------------------------
    def run(self, kind: str, out_dir: str, *, prompt: str = "", image: str | np.ndarray | None = None,
            video: str | None = None, steps: int | None = None, seed: int = 0, frames: int = 24,
            evaluate: bool = True, export: bool = True, world=None, dry_run: bool = False,
            complete: bool = True, prep: bool = True, export_formats: tuple | list | None = None) -> dict:
        from .export.exporters import export_all
        from .qc.metrics import evaluate as qc_eval, quality_gate

        job_id = f"{kind}-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        n_steps = steps if steps is not None else (6 if kind == "text2world" else 0)
        est = self.estimate(kind, steps=n_steps, frames=frames, evaluate=evaluate, export=export)
        report = {"job_id": job_id, "kind": kind, "prompt": prompt, "hardware": self.hw.to_dict(),
                  "estimate": est.to_dict(self.cfg.budget), "license_policy": self.cfg.license.__dict__,
                  "budget_policy": self.cfg.budget.__dict__}
        self.log(f"[job] {job_id}: estimated {est.seconds/60:.1f} min compute, ${est.usd:.2f} paid-API spend")
        self.guard.check_job(job_id, est)  # raises before any work if limits would be exceeded
        if dry_run:
            report["status"] = "dry-run"
            (out / "report.json").write_text(json.dumps(report, indent=1, default=str))
            return report
        self._stages = []
        t0 = time.time()
        s = self.cfg.settings
        try:
            if kind == "text2world":
                from .pipelines.generate import text_to_world
                world, plan = text_to_world(prompt, self.models, s, expand_steps=n_steps, seed=seed, log=self.log, stage=self.stage,
                                            complete=complete)
            elif kind == "image2world":
                from .pipelines.generate import image_to_world
                img = np.asarray(Image.open(image).convert("RGB")) if isinstance(image, str) else image
                world, plan = image_to_world(img, self.models, s, prompt=prompt, expand_steps=n_steps, seed=seed,
                                             log=self.log, stage=self.stage, complete=complete)
            elif kind == "video2world":
                from .pipelines.video import video_to_world
                from .pipelines.video_prep import VideoPrep
                world = video_to_world(video, self.models, s, max_frames=frames, log=self.log, stage=self.stage,
                                       prep=VideoPrep() if prep else None)
            elif kind == "expand":
                from .pipelines.generate import expand_world
                from .planner.scene_planner import ScenePlan
                plan = ScenePlan(**world.meta["plan"])
                plan.seed = seed
                if complete:
                    from .pipelines.generate import complete_world
                    complete_world(world, plan, self.models, s, max_steps=n_steps, log=self.log, stage=self.stage)
                else:
                    expand_world(world, plan, self.models, s, n_steps, log=self.log, stage=self.stage)
            else:
                raise ValueError(kind)
            report["status"] = "ok"
        except Exception as ex:
            report["status"] = "error"
            report["error"] = f"{type(ex).__name__}: {ex}"
            report["traceback"] = traceback.format_exc()
            (out / "report.json").write_text(json.dumps(report, indent=1, default=str))
            raise
        world.save(out / "world")
        if kind in ("text2world", "image2world", "expand"):
            n = len([e for e in world.meta.get("expansion", []) if e.get("note") == ""])
            if n:
                exp_t = sum(x["seconds"] for x in self._stages if x["stage"].startswith("expand:"))
                self.timing.record("expand_step_total", exp_t / n)
        if evaluate:
            with self.stage("qc"):
                qc = qc_eval(world, self.models, prompt or world.meta.get("prompt", ""))
                qc["gate"] = quality_gate(qc, self.cfg.gates or None)
            report["qc"] = qc
            self.timing.record("qc", self._stages[-1]["seconds"])
        if export:
            with self.stage("export"):
                used = [{"name": c.name, "source": c.source, "license": c.license, "commercial": c.commercial,
                         "conditions": c.conditions} for c in self.models.used_cards.values()]
                fmt = {"formats": tuple(export_formats)} if export_formats else {}
                report["export"] = export_all(world, out / "export", models_used=used, **fmt)
            self.timing.record("export", self._stages[-1]["seconds"])
        report["stages"] = self._stages
        report["actual_seconds"] = round(time.time() - t0, 1)
        report["models_used"] = [c.to_dict() for c in self.models.used_cards.values()]
        report["spend_usd"] = 0.0
        (out / "report.json").write_text(json.dumps(report, indent=1, default=str))
        self.log(f"[job] done in {report['actual_seconds']/60:.1f} min (estimated {est.seconds/60:.1f}); "
                 f"gate={'PASS' if report.get('qc', {}).get('gate', {}).get('pass') else 'FAIL/NA'} -> {out}")
        return report


def license_table() -> list[dict]:
    from . import models  # noqa: F401 ensure registration
    return [c.to_dict() for c in REGISTRY.cards()]
