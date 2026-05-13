# Power Market Multi-Agent Simulation（电力市场多智能体实验框架）

面向论文复现实验的**轻量多智能体电力市场**仿真：包含发电商（GenCo）、负荷（Load）、独立系统运行商/市场出清（ISO）三类智能体，以及可扩展的奖励与日志接口，便于接入强化学习、博弈论或均衡求解算法。

## 功能概览

- **单母线优先出清（merit order）**：按报价从低到高分配电量，统一边际电价（LMP），支持价格上下限与缺电（unserved）刻画。
- **环境 `MarketEnv`**：按时段滚动，输出各主体奖励（发电商近似利润、负荷侧效用减支付、ISO 对缺电的惩罚）。
- **实验 runner**：YAML 配置、固定随机种子、批量 episode、结果写入 `runs/*.json`。
- **可扩展点**：`Agent.learn_step` 预留给策略梯度 / 多智能体 RL；`MarketClearing` 可替换为更精细的 DC-OPF 或安全约束经济调度（SCED）包装器。

## 快速开始

```bash
cd Cursor_Test
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
python scripts/run_experiment.py --config configs/default.yaml
```

运行后在 `runs/` 下生成 `summary_*.json`（及可选 `jsonl` 一行摘要）。

## 运行测试

```bash
pytest -q
```

## 目录结构

```
configs/              # 实验超参（市场参数、智能体噪声、日志）
scripts/run_experiment.py
src/power_mas/
  agents/             # GenCo / Load / ISO 与抽象基类
  market/             # 出清逻辑
  env/                # 多时段环境
  experiments/        # 批量实验与落盘
tests/                # 出清单元测试
```

## 论文实验建议用法

1. 在 `configs/` 复制场景文件，调整 `demand_mw`、`num_gencos`、`price_cap`、`seed`、`episodes`、`horizon`。
2. 将你的策略实现为 `Agent` 子类，在 `act` 中输出报价/需求结构，在 `learn_step` 中更新参数。
3. 在 `experiments/runner.py` 中扩展指标（如 Lerner 指数、HHI、碳价耦合等）并写入 JSON，便于画图与统计检验。

## 许可证

MIT（可按需在仓库中补充 `LICENSE` 文件）。

## 安全提醒

**切勿**将 GitHub Personal Access Token、私钥或账号密码提交到仓库或贴在公开渠道。若 token 已泄露，请立刻在 GitHub 上**撤销**并重新生成。

## 推送到 GitHub

```bash
git remote add origin git@github.com:ChengYuanzhe/Cursor_Test.git
git branch -M main
git push -u origin main
```

若使用 HTTPS，请通过 Git Credential Manager 或环境变量安全注入凭据，避免把 token 写进命令历史或配置文件。
