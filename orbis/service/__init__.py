"""Orbis engine service: a local HTTP API, a persistent job queue, a world library and the Orbis assistant.

The service wraps the existing engine (``orbis.orchestrator.Engine`` and the pipelines). It does not change how they
work. Heavy jobs run one at a time in a separate worker process. So a crash or an out-of-memory error in a job
cannot take the API down, and cancelling a job really stops it.

Start it with ``python -m orbis serve``. The API reference and the integration guide are in ``docs/API.md``.
"""

API_VERSION = "v1"
SERVICE_VERSION = "0.1.0"
