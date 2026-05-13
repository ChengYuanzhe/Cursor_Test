from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from power_mas.agents.base import AgentStep
from power_mas.agents.genco import GenCoAgent, GenCoParams
from power_mas.agents.iso import ISOAgent
from power_mas.agents.load import LoadAgent, LoadParams
from power_mas.market.clearing import MarketClearing


@dataclass
class MarketEnvConfig:
    num_gencos: int = 4
    num_loads: int = 2
    demand_mw: float = 800.0
    price_cap: float = 500.0
    price_floor: float = 0.0
    seed: int = 0
    genco_markup: float = 1.12
    genco_bid_noise_std: float = 2.0
    load_elasticity: float = 0.02
    load_voll: float = 5000.0


@dataclass
class StepResult:
    obs: dict[str, Any]
    rewards: dict[str, float]
    done: bool
    info: dict[str, Any]
    traces: list[AgentStep] = field(default_factory=list)


class MarketEnv:
    """Multi-period single-bus market: GenCos, loads, ISO clearing."""

    def __init__(self, config: MarketEnvConfig) -> None:
        self.config = config
        self.rng = np.random.default_rng(config.seed)
        clearing = MarketClearing(config.price_cap, config.price_floor)
        self.iso = ISOAgent("iso-0", clearing)

        caps = np.linspace(150, 350, num=config.num_gencos)
        mcs = np.linspace(20, 80, num=config.num_gencos)
        self.gencos: list[GenCoAgent] = []
        for i in range(config.num_gencos):
            p = GenCoParams(
                capacity_mw=float(caps[i]),
                marginal_cost=float(mcs[i]),
                markup=config.genco_markup,
                bid_noise_std=config.genco_bid_noise_std,
            )
            self.gencos.append(GenCoAgent(f"genco-{i}", p))

        share = config.demand_mw / max(1, config.num_loads)
        self.loads: list[LoadAgent] = []
        for j in range(config.num_loads):
            lp = LoadParams(
                target_mw=float(share),
                voll=config.load_voll,
                elasticity=config.load_elasticity,
            )
            self.loads.append(LoadAgent(f"load-{j}", lp))

        self.t = 0
        self.horizon = 24
        self._last_lmp = 50.0

    def reset(self, *, horizon: int = 24) -> dict[str, Any]:
        self.t = 0
        self.horizon = horizon
        self.rng = np.random.default_rng(self.config.seed)
        for a in self.gencos + self.loads + [self.iso]:
            a.reset(self.rng)
        self._last_lmp = 50.0
        return self._obs()

    def _obs(self) -> dict[str, Any]:
        return {
            "t": self.t,
            "lmp_forecast": self._last_lmp,
            "demand_mw": self.config.demand_mw,
        }

    def step(self) -> StepResult:
        obs = self._obs()
        supply_actions: list[dict[str, Any]] = []
        for g in self.gencos:
            act = dict(g.act(obs, self.rng))
            act["agent_id"] = g.agent_id
            supply_actions.append(act)

        demand_actions: list[dict[str, Any]] = []
        for ld in self.loads:
            act = dict(ld.act(obs, self.rng))
            act["agent_id"] = ld.agent_id
            demand_actions.append(act)

        outcome = self.iso.clear(
            supply_bids=supply_actions,
            demand_bids=demand_actions,
            total_demand_mw=self.config.demand_mw,
        )
        self._last_lmp = outcome.clearing_price

        rewards: dict[str, float] = {}
        traces: list[AgentStep] = []

        dispatch = {aid: mw for aid, mw in outcome.accepted}
        for g in self.gencos:
            mw = dispatch.get(g.agent_id, 0.0)
            mc = g.params.marginal_cost
            profit = (outcome.clearing_price - mc) * mw
            rewards[g.agent_id] = float(profit)
            act = next(x for x in supply_actions if x["agent_id"] == g.agent_id)
            st = AgentStep(
                agent_id=g.agent_id,
                role="genco",
                action={k: act[k] for k in ("bid_price_per_mwh", "max_mw", "min_mw") if k in act},
                reward=float(profit),
                info={"mw": mw, "lmp": outcome.clearing_price},
            )
            traces.append(st)
            g.learn_step(st)

        payment_load = outcome.consumer_payment / max(1, len(self.loads))
        for ld in self.loads:
            u = ld.params.voll * ld.params.target_mw
            consumer_surplus = float(u - payment_load)
            rewards[ld.agent_id] = consumer_surplus
            act = next(x for x in demand_actions if x["agent_id"] == ld.agent_id)
            st = AgentStep(
                agent_id=ld.agent_id,
                role="load",
                action={k: act[k] for k in act if k != "agent_id"},
                reward=consumer_surplus,
                info={"lmp": outcome.clearing_price, "payment_share": payment_load},
            )
            traces.append(st)
            ld.learn_step(st)

        iso_reward = float(-outcome.unserved_mw * self.config.load_voll)
        rewards[self.iso.agent_id] = iso_reward
        traces.append(
            AgentStep(
                agent_id=self.iso.agent_id,
                role="iso",
                action={},
                reward=iso_reward,
                info={
                    "unserved_mw": outcome.unserved_mw,
                    "lmp": outcome.clearing_price,
                    "social_cost": outcome.social_cost,
                },
            )
        )

        self.t += 1
        done = self.t >= self.horizon
        info = {
            "clearing_price": outcome.clearing_price,
            "unserved_mw": outcome.unserved_mw,
            "accepted": outcome.accepted,
            "social_cost": outcome.social_cost,
        }
        return StepResult(obs=obs, rewards=rewards, done=done, info=info, traces=traces)
