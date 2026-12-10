"""Model registry: every backend declares its license, hardware needs and cost.

Selection is policy-driven, so stronger models can be dropped in (or swapped out)
without touching pipelines. Pipelines ask for a *task* ("depth", "text2image",
"inpaint", "segment", "score"), never for a specific model.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Callable


class LicenseBlocked(RuntimeError):
    pass


@dataclass
class ModelCard:
    name: str
    task: str
    source: str  # e.g. HF repo id
    license: str
    commercial: str  # "yes" | "conditional" | "revenue_cap" | "no" | "unknown"
    conditions: str = ""
    params_m: float = 0.0
    ram_gb: float = 1.0
    devices: tuple = ("cpu", "cuda")
    priority: int = 0  # higher wins among eligible backends
    est_seconds_cpu: float = 1.0  # per call at reference resolution (measured where noted)
    est_seconds_gpu: float = 0.2
    paid: bool = False
    usd_per_call: float | None = None  # only for paid providers; None = unknown => blocked
    tags: tuple = field(default_factory=tuple)

    def to_dict(self):
        return asdict(self)


@dataclass
class LicensePolicy:
    mode: str = "commercial"  # "commercial" | "research"
    accept_revenue_capped: bool = False  # e.g. Stability AI Community License (< $1M revenue)
    deny: tuple = ()

    def allows(self, card: ModelCard) -> tuple[bool, str]:
        if card.name in self.deny:
            return False, "denied by config"
        if self.mode == "research":
            return True, "research mode"
        if card.commercial in ("yes", "conditional"):
            return True, card.commercial
        if card.commercial == "revenue_cap":
            return (self.accept_revenue_capped, "revenue-capped license" + ("" if self.accept_revenue_capped else " not accepted"))
        return False, f"license '{card.license}' is not cleared for commercial use"


class Registry:
    def __init__(self):
        self._items: dict[str, tuple[ModelCard, Callable]] = {}

    def register(self, card: ModelCard, factory: Callable):
        self._items[card.name] = (card, factory)

    def cards(self, task: str | None = None) -> list[ModelCard]:
        return [c for c, _ in self._items.values() if task is None or c.task == task]

    def get(self, name: str):
        return self._items[name]

    def select(self, task: str, policy: LicensePolicy, device: str, prefer: str | None = None) -> tuple[ModelCard, Callable]:
        reasons = []
        cands = []
        for card, fac in self._items.values():
            if card.task != task:
                continue
            ok, why = policy.allows(card)
            if not ok:
                reasons.append(f"{card.name}: {why}")
                continue
            if device not in card.devices:
                reasons.append(f"{card.name}: needs {card.devices}, have {device}")
                continue
            if card.paid:
                reasons.append(f"{card.name}: paid provider (only used when explicitly requested)")
                if prefer != card.name:
                    continue
            cands.append((card.name == prefer, card.priority, card, fac))
        if not cands:
            raise LicenseBlocked(f"no eligible backend for task '{task}': " + "; ".join(reasons))
        cands.sort(key=lambda x: (x[0], x[1]), reverse=True)
        return cands[0][2], cands[0][3]


REGISTRY = Registry()
