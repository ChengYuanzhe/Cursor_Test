from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from power_mas.env.market_env import MarketEnv, MarketEnvConfig


@dataclass
class ExperimentConfig:
    seed: int = 42
    episodes: int = 5
    horizon: int = 24
    market: dict[str, Any] | None = None
    agents: dict[str, Any] | None = None
    logging: dict[str, Any] | None = None

    @staticmethod
    def from_yaml(path: str | Path) -> ExperimentConfig:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return ExperimentConfig(
            seed=int(data.get("seed", 42)),
            episodes=int(data.get("episodes", 5)),
            horizon=int(data.get("horizon", 24)),
            market=dict(data.get("market", {})),
            agents=dict(data.get("agents", {})),
            logging=dict(data.get("logging", {})),
        )


def run_experiment(cfg: ExperimentConfig) -> dict[str, Any]:
    mkt = cfg.market or {}
    ag = cfg.agents or {}
    log_cfg = cfg.logging or {}
    out_dir = Path(log_cfg.get("out_dir", "runs"))
    out_dir.mkdir(parents=True, exist_ok=True)

    env_cfg = MarketEnvConfig(
        num_gencos=int(mkt.get("num_gencos", 4)),
        num_loads=int(mkt.get("num_loads", 2)),
        demand_mw=float(mkt.get("demand_mw", 800.0)),
        price_cap=float(mkt.get("price_cap", 500.0)),
        price_floor=float(mkt.get("price_floor", 0.0)),
        seed=cfg.seed,
        genco_markup=float(ag.get("genco", {}).get("markup", 1.12)),
        genco_bid_noise_std=float(ag.get("genco", {}).get("noise_std", 2.0)),
        load_elasticity=float(ag.get("load", {}).get("elasticity", 0.02)),
        load_voll=float(ag.get("load", {}).get("voll", 5000.0)),
    )

    summary: dict[str, Any] = {
        "config": asdict(cfg),
        "episodes": [],
    }

    for ep in range(cfg.episodes):
        env = MarketEnv(env_cfg)
        env.reset(horizon=cfg.horizon)
        ep_lmp: list[float] = []
        ep_unserved: list[float] = []
        ep_social: list[float] = []
        ep_rewards: dict[str, list[float]] = {}

        for _ in range(cfg.horizon):
            step = env.step()
            ep_lmp.append(float(step.info["clearing_price"]))
            ep_unserved.append(float(step.info["unserved_mw"]))
            ep_social.append(float(step.info["social_cost"]))
            for aid, r in step.rewards.items():
                ep_rewards.setdefault(aid, []).append(float(r))

        summary["episodes"].append(
            {
                "episode": ep,
                "mean_lmp": float(sum(ep_lmp) / max(1, len(ep_lmp))),
                "mean_unserved_mw": float(sum(ep_unserved) / max(1, len(ep_unserved))),
                "mean_social_cost": float(sum(ep_social) / max(1, len(ep_social))),
                "mean_reward": {k: float(sum(v) / max(1, len(v))) for k, v in ep_rewards.items()},
            }
        )

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    json_path = out_dir / f"summary_{stamp}.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if log_cfg.get("save_jsonl", True):
        jl = out_dir / f"summary_{stamp}.jsonl"
        jl.write_text(json.dumps(summary) + "\n", encoding="utf-8")

    summary["artifact"] = str(json_path)
    return summary
