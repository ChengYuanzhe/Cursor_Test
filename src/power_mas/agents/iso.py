from __future__ import annotations

from typing import Any, Mapping

from power_mas.agents.base import Agent, AgentStep
from power_mas.market.clearing import MarketClearing, MarketOutcome


class ISOAgent(Agent):
    """System operator: runs security-constrained economic dispatch (stub -> merit order)."""

    def __init__(self, agent_id: str, clearing: MarketClearing) -> None:
        super().__init__(agent_id)
        self.clearing = clearing
        self.last_outcome: MarketOutcome | None = None

    def reset(self, rng) -> None:
        self.last_outcome = None

    def act(self, obs: Mapping[str, Any], rng) -> Mapping[str, float]:
        # ISO does not take a market action in this baseline; clearing is called by env.
        return {}

    def clear(
        self,
        supply_bids: list[dict[str, Any]],
        demand_bids: list[dict[str, Any]],
        total_demand_mw: float,
    ) -> MarketOutcome:
        self.last_outcome = self.clearing.clear_merit_order(
            supply_bids=supply_bids,
            demand_bids=demand_bids,
            total_demand_mw=total_demand_mw,
        )
        return self.last_outcome

    def learn_step(self, step: AgentStep) -> None:
        _ = step
