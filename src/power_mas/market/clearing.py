from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence


@dataclass(frozen=True)
class SupplyBid:
    agent_id: str
    price_per_mwh: float
    max_mw: float
    min_mw: float = 0.0


@dataclass(frozen=True)
class MarketOutcome:
    clearing_price: float
    accepted: list[tuple[str, float]]  # (agent_id, mw)
    social_cost: float
    consumer_payment: float
    producer_revenue: float
    unserved_mw: float


class MarketClearing:
    """Single-bus merit-order clearing with uniform LMP (price cap/floor)."""

    def __init__(self, price_cap: float, price_floor: float) -> None:
        self.price_cap = float(price_cap)
        self.price_floor = float(price_floor)

    def clear_merit_order(
        self,
        supply_bids: Sequence[Mapping[str, Any]],
        demand_bids: Sequence[Mapping[str, Any]],
        total_demand_mw: float,
    ) -> MarketOutcome:
        bids: list[SupplyBid] = []
        for b in supply_bids:
            bids.append(
                SupplyBid(
                    agent_id=str(b["agent_id"]),
                    price_per_mwh=float(b["bid_price_per_mwh"]),
                    max_mw=float(b["max_mw"]),
                    min_mw=float(b.get("min_mw", 0.0)),
                )
            )
        bids.sort(key=lambda x: x.price_per_mwh)

        remaining = float(total_demand_mw)
        accepted: list[tuple[str, float]] = []
        social_cost = 0.0
        marginal_price = self.price_floor

        for bid in bids:
            if remaining <= 0:
                break
            available = max(0.0, bid.max_mw - bid.min_mw)
            mw = min(available, remaining)
            if mw <= 0:
                continue
            social_cost += mw * bid.price_per_mwh
            accepted.append((bid.agent_id, mw))
            remaining -= mw
            marginal_price = bid.price_per_mwh

        unserved = max(0.0, remaining)
        clearing_price = max(self.price_floor, min(self.price_cap, marginal_price))
        if unserved > 0:
            clearing_price = self.price_cap

        total_mw = sum(mw for _, mw in accepted)
        consumer_payment = clearing_price * total_mw
        producer_revenue = clearing_price * total_mw

        _ = demand_bids  # reserved for elastic demand / demand-side bidding extensions

        return MarketOutcome(
            clearing_price=clearing_price,
            accepted=accepted,
            social_cost=social_cost,
            consumer_payment=consumer_payment,
            producer_revenue=producer_revenue,
            unserved_mw=unserved,
        )
