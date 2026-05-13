from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from power_mas.agents.base import Agent, AgentStep


@dataclass
class GenCoParams:
    capacity_mw: float
    marginal_cost: float
    min_output_mw: float = 0.0
    markup: float = 1.15
    bid_noise_std: float = 0.0


class GenCoAgent(Agent):
    """Strategic supplier: linear supply offer around marginal cost."""

    def __init__(self, agent_id: str, params: GenCoParams) -> None:
        super().__init__(agent_id)
        self.params = params
        self._last_bid_price: float = 0.0

    def reset(self, rng) -> None:
        self._last_bid_price = float(self.params.marginal_cost * self.params.markup)

    def act(self, obs: Mapping[str, Any], rng) -> Mapping[str, float]:
        p0 = float(self.params.marginal_cost * self.params.markup)
        noise = float(rng.normal(0.0, self.params.bid_noise_std)) if self.params.bid_noise_std > 0 else 0.0
        bid_price = max(0.0, p0 + noise)
        self._last_bid_price = bid_price
        return {
            "bid_price_per_mwh": bid_price,
            "max_mw": float(self.params.capacity_mw),
            "min_mw": float(self.params.min_output_mw),
        }

    def learn_step(self, step: AgentStep) -> None:
        # Placeholder for policy-gradient / actor-critic updates.
        _ = step
