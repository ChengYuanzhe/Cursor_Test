#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Allow running without installation: repo root on path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from power_mas.experiments.runner import ExperimentConfig, run_experiment  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description="Run power market multi-agent baseline experiment.")
    p.add_argument("--config", type=Path, default=ROOT / "configs" / "default.yaml")
    args = p.parse_args()
    cfg = ExperimentConfig.from_yaml(args.config)
    out = run_experiment(cfg)
    print(json.dumps({"artifact": out.get("artifact"), "episodes": len(out.get("episodes", []))}, indent=2))


if __name__ == "__main__":
    main()
