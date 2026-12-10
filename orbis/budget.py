"""Cost estimation and hard spending controls.

Defaults are fail-closed: no paid provider can be called and the money budget is $0.
A paid call needs ALL of the following:
  1. budget.allow_paid = true in config,
  2. a per-job and per-month cap large enough for the estimate,
  3. a known price for the provider (unknown price => blocked),
  4. the environment variable ORBIS_SPEND_AUTHORIZATION set to the exact job id.
Every authorised charge is appended to a JSONL ledger before the call is made.
Local compute is tracked as compute-seconds (and optionally electricity cost).
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path


class SpendingBlocked(RuntimeError):
    pass


class ComputeBudgetExceeded(RuntimeError):
    pass


@dataclass
class BudgetPolicy:
    allow_paid: bool = False
    max_usd_per_job: float = 0.0
    max_usd_per_month: float = 0.0
    max_compute_minutes_per_job: float = 60.0
    electricity_usd_per_kwh: float = 0.0  # set to estimate local energy cost
    machine_watts: float = 150.0


@dataclass
class StageEstimate:
    stage: str
    backend: str
    calls: int
    seconds: float
    usd: float = 0.0
    paid: bool = False


@dataclass
class CostEstimate:
    stages: list = field(default_factory=list)

    @property
    def seconds(self):
        return sum(s.seconds for s in self.stages)

    @property
    def usd(self):
        return sum(s.usd for s in self.stages)

    def to_dict(self, policy: BudgetPolicy | None = None):
        d = {"total_seconds": round(self.seconds, 1), "total_usd_paid_apis": round(self.usd, 4),
             "stages": [asdict(s) for s in self.stages]}
        if policy and policy.electricity_usd_per_kwh > 0:
            d["est_electricity_usd"] = round(self.seconds / 3600 * policy.machine_watts / 1000 * policy.electricity_usd_per_kwh, 4)
        return d


class TimingCalibration:
    """Running average of measured stage durations, used to refine future estimates."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.data = json.loads(self.path.read_text()) if self.path.exists() else {}

    def get(self, key: str, default: float) -> float:
        v = self.data.get(key)
        return float(v["mean"]) if v else default

    def record(self, key: str, seconds: float):
        v = self.data.get(key, {"mean": seconds, "n": 0})
        n = v["n"] + 1
        v["mean"] = v["mean"] + (seconds - v["mean"]) / n if v["n"] else seconds
        v["n"] = n
        self.data[key] = v
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, indent=1))


class SpendGuard:
    def __init__(self, policy: BudgetPolicy, ledger_path: Path):
        self.policy = policy
        self.ledger_path = Path(ledger_path)

    def _month_spent(self) -> float:
        if not self.ledger_path.exists():
            return 0.0
        month = time.strftime("%Y-%m")
        tot = 0.0
        for line in self.ledger_path.read_text().splitlines():
            r = json.loads(line)
            if r.get("month") == month:
                tot += float(r.get("usd", 0))
        return tot

    def check_job(self, job_id: str, est: CostEstimate):
        """Called before a job starts. Raises if compute or money limits would be exceeded."""
        if est.seconds > self.policy.max_compute_minutes_per_job * 60:
            raise ComputeBudgetExceeded(
                f"estimated {est.seconds/60:.1f} min > limit {self.policy.max_compute_minutes_per_job} min")
        if est.usd > 0:
            self.authorize(job_id, "job-total", est.usd)

    def authorize(self, job_id: str, provider: str, usd: float | None):
        p = self.policy
        if usd is None:
            raise SpendingBlocked(f"{provider}: price unknown; refusing to call a paid API with unknown cost")
        if usd <= 0:
            return
        if not p.allow_paid:
            raise SpendingBlocked(f"{provider}: paid calls are disabled (budget.allow_paid=false); est ${usd:.2f}")
        if usd > p.max_usd_per_job:
            raise SpendingBlocked(f"{provider}: est ${usd:.2f} > per-job cap ${p.max_usd_per_job:.2f}")
        if self._month_spent() + usd > p.max_usd_per_month:
            raise SpendingBlocked(f"{provider}: monthly cap ${p.max_usd_per_month:.2f} would be exceeded")
        if os.environ.get("ORBIS_SPEND_AUTHORIZATION") != job_id:
            raise SpendingBlocked(f"{provider}: set ORBIS_SPEND_AUTHORIZATION={job_id} to explicitly authorise this job's spend")

    def record(self, job_id: str, provider: str, usd: float, meta: dict | None = None):
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.ledger_path, "a") as f:
            f.write(json.dumps({"t": time.time(), "month": time.strftime("%Y-%m"), "job": job_id,
                                "provider": provider, "usd": usd, "meta": meta or {}}) + "\n")
