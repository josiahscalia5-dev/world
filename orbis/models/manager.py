"""Lazy model loading with a RAM budget (LRU eviction) and license-policy selection."""

from __future__ import annotations

import gc
import time
from collections import OrderedDict

from ..registry import REGISTRY, LicensePolicy, ModelCard


class ModelManager:
    def __init__(self, policy: LicensePolicy, device: str = "cpu", ram_budget_gb: float = 10.0,
                 prefer: dict | None = None, dtype: str = "auto", on_load=None):
        self.policy = policy
        self.device = device
        self.ram_budget_gb = ram_budget_gb
        self.prefer = prefer or {}
        self.dtype = dtype
        self._loaded: OrderedDict[str, tuple[ModelCard, object]] = OrderedDict()
        self.on_load = on_load
        self.used_cards: dict[str, ModelCard] = {}

    def card_for(self, task: str) -> ModelCard:
        return REGISTRY.select(task, self.policy, self.device, self.prefer.get(task))[0]

    def get(self, task: str):
        card, factory = REGISTRY.select(task, self.policy, self.device, self.prefer.get(task))
        if card.name in self._loaded:
            self._loaded.move_to_end(card.name)
            return self._loaded[card.name][1]
        self._make_room(card.ram_gb)
        t = time.time()
        model = factory(device=self.device, dtype=self.dtype)
        self._loaded[card.name] = (card, model)
        self.used_cards[card.name] = card
        if self.on_load:
            self.on_load(card, time.time() - t)
        return model

    def _make_room(self, need_gb: float):
        while self._loaded and sum(c.ram_gb for c, _ in self._loaded.values()) + need_gb > self.ram_budget_gb:
            name, _ = self._loaded.popitem(last=False)
            gc.collect()

    def unload_all(self):
        self._loaded.clear()
        gc.collect()
