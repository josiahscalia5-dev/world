"""Configuration (YAML) -> typed objects. Defaults are safe: commercial-only licenses,
$0 money budget, paid providers disabled."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path

import yaml

from .budget import BudgetPolicy
from .pipelines.core import Settings
from .registry import LicensePolicy


@dataclass
class Config:
    device: str | None = None  # auto
    dtype: str = "auto"
    ram_budget_gb: float = 10.0
    prefer: dict = field(default_factory=dict)  # task -> backend name
    license: LicensePolicy = field(default_factory=LicensePolicy)
    budget: BudgetPolicy = field(default_factory=BudgetPolicy)
    settings: Settings = field(default_factory=Settings)
    gates: dict = field(default_factory=dict)
    state_dir: str = ".orbis"  # ledger + timing calibration

    @staticmethod
    def load(path: str | Path | None = None) -> "Config":
        c = Config()
        if path is None:
            return c
        d = yaml.safe_load(Path(path).read_text()) or {}
        for k, v in d.items():
            if k == "license":
                c.license = LicensePolicy(**{**c.license.__dict__, **v, "deny": tuple(v.get("deny", ()))})
            elif k == "budget":
                c.budget = BudgetPolicy(**{**c.budget.__dict__, **v})
            elif k == "settings":
                valid = {f.name for f in fields(Settings)}
                c.settings = Settings(**{**c.settings.__dict__, **{a: b for a, b in v.items() if a in valid}})
            elif k == "gates":
                c.gates = {a: tuple(b) for a, b in v.items()}
            elif hasattr(c, k):
                setattr(c, k, v)
            else:
                raise KeyError(f"unknown config key: {k}")
        return c
