from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Mapping


@dataclass(frozen=True)
class AgentStep:
    """One agent's contribution for logging / MARL interfaces."""

    agent_id: str
    role: str
    action: Mapping[str, Any]
    reward: float
    info: Mapping[str, Any]


class Agent(ABC):
    """Minimal agent interface: observe, act, receive reward signal."""

    def __init__(self, agent_id: str) -> None:
        self.agent_id = agent_id

    @abstractmethod
    def reset(self, rng) -> None:
        """Reset internal state for a new episode."""

    @abstractmethod
    def act(self, obs: Mapping[str, Any], rng) -> Mapping[str, float]:
        """Return a structured action (e.g. bid prices/quantities)."""

    @abstractmethod
    def learn_step(self, step: AgentStep) -> None:
        """Optional learning hook (no-op for scripted baselines)."""
