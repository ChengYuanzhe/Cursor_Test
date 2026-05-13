from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from power_mas.agents.base import Agent, AgentStep


@dataclass
class LoadParams:
    target_mw: float
    voll: float  # value of lost load ($/MWh), upper bound on willingness to pay
    elasticity: float  # MW shift per $/MWh deviation from reference price


class LoadAgent(Agent):
    """Price-responsive load: bids a demand curve pivoting around forecast price."""

    def __init__(self, agent_id: str, params: LoadParams) -> None:
        super().__init__(agent_id)
        self.params = params
        self._ref_price = 50.0

    def reset(self, rng) -> None:
        self._ref_price = 50.0

    def act(self, obs: Mapping[str, Any], rng) -> Mapping[str, float]:
        if "lmp_forecast" in obs:
            self._ref_price = float(obs["lmp_forecast"])
        max_wtp = min(self.params.voll, max(self._ref_price, 1.0) * 1.15 + 5.0)
        return {
            "demand_mw": float(self.params.target_mw),
            "max_wtp_per_mwh": float(max_wtp),
            "elasticity_mw_per_mwh": float(self.params.elasticity),
        }

    def learn_step(self, step: AgentStep) -> None:
        _ = step
