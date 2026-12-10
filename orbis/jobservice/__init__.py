"""Local job service for Orbis: a queue, a worker and a small JSON HTTP API.

Each job runs the existing CLI (``python -m orbis <kind> ...``) in its own process, so the
engine's SpendGuard, license policy and quality gates apply unchanged, a job can be cancelled
without stopping the server, and model memory is released when the job ends.

Standard library only (sqlite3, http.server, subprocess). Start with::

    python -m orbis.jobservice --port 8700

See ``DUET_CHANGES.md`` (section 1) for the API.
"""

from .store import JOB_STATES, JobStore
from .jobs import ValidationError, build_command, validate_request
from .worker import Worker

__all__ = ["JOB_STATES", "JobStore", "ValidationError", "build_command", "validate_request", "Worker"]
