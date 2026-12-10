"""Template for paid/remote providers (e.g. a hosted world-model API).

NOT ENABLED and NOT TESTED: no paid provider is registered by default. This file shows
the mandatory pattern: every network call that can cost money must go through
SpendGuard.authorize() *before* the request and SpendGuard.record() after it.
"""

from __future__ import annotations

from ..budget import SpendGuard


class PaidProvider:
    name = "paid-provider"
    usd_per_call: float | None = None  # must be set from the provider's published price

    def __init__(self, guard: SpendGuard, job_id: str):
        self.guard = guard
        self.job_id = job_id

    def call(self, *args, **kwargs):
        self.guard.authorize(self.job_id, self.name, self.usd_per_call)  # raises unless authorised
        result = self._request(*args, **kwargs)
        self.guard.record(self.job_id, self.name, self.usd_per_call or 0.0)
        return result

    def _request(self, *args, **kwargs):  # pragma: no cover - intentionally unimplemented
        raise NotImplementedError("Implement the provider request here; it is reached only after authorisation.")
