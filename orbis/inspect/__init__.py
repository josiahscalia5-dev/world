"""Automatic visual accuracy inspection (Claude Duet, Precision AI).

Numpy-only checks that turn a finished world into a list of concrete, located problems with suggested
corrections: source-view fidelity by image tile, mesh defects (floaters, depth streaks, holes, tilt) and
panorama defects (seam, unknown area). ``inspect_job`` runs them all on an engine job folder and writes
``export/inspection.json``. Nothing here needs a GPU, numba, scipy or torch.
"""

from .image import compare_views
from .mesh import mesh_components, mesh_findings
from .panorama import panorama_findings
from .render import render_points
from .sfm import filter_sparse_outliers, sfm_findings

__all__ = ["compare_views", "mesh_components", "mesh_findings", "panorama_findings", "render_points", "inspect_job", "sfm_findings", "filter_sparse_outliers"]


def inspect_job(*a, **k):
    from .job import inspect_job as _ij
    return _ij(*a, **k)
