"""Measure a finished text/image->world run directory (STATUS 5.5 onwards).

Gallery coverage (orbis/viz.py, the same views as STATUS 5.3), the completeness probe suite from
report.json, rotation-only probes (identical cameras in every world, so comparable across runs),
the expansion log per direction and per direction class, splat provenance, and export stats.
Writes <results>/<tag>.json and <results>/<tag>_contact_sheet.jpg.

    python -I benchmarks/measure_world.py .runs/t2w_living_complete t2w_living_complete results
"""
import json
import shutil
import sys
from collections import OrderedDict
from pathlib import Path

import numpy as np

from orbis.qc.metrics import orientation_plausibility, splat_provenance
from orbis.viz import contact_sheet, gallery
from orbis.world import World

ALIGN_KEYS = ("scale", "seam_samples", "seam_eligible", "seam_raw", "seam_raw_p90", "seam_field", "seam_field_p90",
              "field_used", "field_hole_shift_p95", "field_hole_shift_max", "failure")
RECORD_KEYS = ("phase", "view_key", "attempt", "hole_frac", "seam_rel_err", "accepted", "soft_accept", "skipped",
               "seam_vacuous", "seconds", "color_seam_before", "color_seam_after", "note")


def direction_class(rec: dict) -> str:
    key, phase = rec.get("view_key", ""), rec.get("phase") or ""
    if key.endswith("pitch90") and phase in ("ceiling", "sky"):
        return "zenith"
    if key.endswith("pitch-90") and phase in ("floor", "ground"):
        return "nadir"
    return phase or "greedy"


def expansion_summary(exp: list) -> dict:
    last = OrderedDict()
    for e in exp:  # the last attempt per direction decides (revisits included)
        last[e["view_key"]] = e
    outcome = {k: ("soft" if e.get("soft_accept") else "hard" if e.get("accepted") else
                   "skipped" if e.get("skipped") or e.get("note") == "nothing to reveal" else "failed")
               for k, e in last.items()}
    classes: dict = {}
    for k, e in last.items():
        c = classes.setdefault(direction_class(e), {"hard": 0, "soft": 0, "failed": 0, "skipped": 0, "failed_keys": []})
        c[outcome[k]] += 1
        if outcome[k] == "failed":
            c["failed_keys"].append(k)
    fields = [e.get("align", {}) for e in exp if e.get("align", {}).get("field_used")]
    return {"view_keys_tried": len(last), "accepted_views": sum(o in ("hard", "soft") for o in outcome.values()),
            "soft_accepted": sum(o == "soft" for o in outcome.values()),
            "failed_views": [k for k, o in outcome.items() if o == "failed"],
            "rejected_attempts": sum(not e.get("accepted") and not e.get("skipped") and e.get("note") != "nothing to reveal"
                                     for e in exp),
            "attempts_total": len(exp), "by_class": classes,
            "field_used_attempts": len(fields),
            "field_used_accepted": sum(1 for e in exp if e.get("accepted") and e.get("align", {}).get("field_used")),
            "field_hole_shift_p95_max": max((f.get("field_hole_shift_p95", 0.0) for f in fields), default=None),
            "per_view": [{**{k: e.get(k) for k in RECORD_KEYS},
                          "align": {k: e.get("align", {}).get(k) for k in ALIGN_KEYS if k in e.get("align", {})}}
                         for e in exp]}


def measure(run_dir: str, tag: str, results: str) -> dict:
    run, res = Path(run_dir), Path(results)
    res.mkdir(parents=True, exist_ok=True)
    rep = json.loads((run / "report.json").read_text())
    w = World.load(run / "world")
    g = gallery(w, run / "gallery")
    sheet = contact_sheet(run / "gallery", g["images"])
    shutil.copy(sheet, res / f"{tag}_contact_sheet.jpg")
    qc = rep.get("qc", {})
    comp = qc.get("completeness", {})
    per = comp.get("per_probe", {})
    rot = {k: v for k, v in per.items() if k.startswith("rot_")}
    walk = {k: v for k, v in per.items() if k.startswith("move_")}
    exp = w.meta.get("expansion", [])
    stages = rep.get("stages", [])
    exp_secs = [s["seconds"] for s in stages if s["stage"].startswith("expand:")]
    summary = expansion_summary(exp)
    summary["seconds_per_attempt_median"] = round(float(np.median(exp_secs)), 1) if exp_secs else None
    est = rep.get("estimate")
    out = {
        "tag": tag, "job_id": rep.get("job_id"), "status": rep.get("status"), "prompt": rep.get("prompt"),
        "planner": "greedy" if "greedy" in tag else "complete",
        "estimate_min": round(est["total_seconds"] / 60, 1) if isinstance(est, dict) and "total_seconds" in est else est,
        "actual_min": round(rep.get("actual_seconds", 0) / 60, 1),
        "views": len(w.views), "gaussians": len(w.gaussians), "mesh_faces": int(w.mesh.n_faces),
        "expansion": summary,
        "completion": w.meta.get("completion"),
        "gallery": {f["name"]: f["coverage"] for f in g["images"] if "coverage" in f and f["kind"] == "splat"},
        "gallery_clay": {f["name"]: f["coverage"] for f in g["images"] if "coverage" in f and f["kind"] == "clay"},
        "gallery_scene_scale_m": g["scene_scale_m"],
        "completeness": {k: comp.get(k) for k in ("n_probes", "coverage_mean", "coverage_min", "solid_coverage_mean",
                                                   "solid_coverage_min", "probes_ge_99", "worst")},
        "rotation_probes": {"n": len(rot), "mean": round(float(np.mean(list(rot.values()))), 4) if rot else None,
                            "min": round(float(np.min(list(rot.values()))), 4) if rot else None, "per_probe": rot},
        "walk_probes": {"n": len(walk), "mean": round(float(np.mean(list(walk.values()))), 4) if walk else None,
                        "per_probe": walk},
        "provenance": splat_provenance(w),
        "orientation": orientation_plausibility(w),
        "fidelity": qc.get("fidelity", {}).get("psnr_mean"), "coverage_mean": qc.get("coverage", {}).get("coverage_mean"),
        "floater_frac": qc.get("splats", {}).get("floater_frac"),
        "seam_rel_err_max": qc.get("consistency", {}).get("seam_rel_err_max"),
        "consistency": qc.get("consistency"),
        "alignment": qc.get("alignment"), "gate": qc.get("gate"),
        "export": {k: rep.get("export", {}).get(k) for k in ("files", "stats")},
        "export_report": rep.get("export", {}).get("export_report"),
        "stages": stages,
    }
    (res / f"{tag}.json").write_text(json.dumps(out, indent=1, default=str))
    brief = {k: out[k] for k in ("tag", "status", "actual_min", "views", "gaussians", "gallery", "completeness",
                                 "rotation_probes", "provenance")}
    brief["orientation"] = {k: out["orientation"][k] for k in ("n_views", "below_threshold", "mean_by_surface")}
    brief["expansion"] = {k: v for k, v in summary.items() if k != "per_view"}
    print(json.dumps(brief, indent=1, default=str)[:8000])
    return out


if __name__ == "__main__":
    measure(sys.argv[1], sys.argv[2], sys.argv[3])
