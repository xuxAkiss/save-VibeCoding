"""Base class shared by all 4 VibeResume specialized agents."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from src.llm_client import BaseLLMClient
from src.tools import VibeResumeToolbox


class BaseVibeAgent(ABC):
    """Abstract base agent supporting both standalone execution and group-chat collaboration."""

    name: str = "BaseAgent"
    role_title: str = "智能体"

    def __init__(self, llm_client: BaseLLMClient, toolbox: VibeResumeToolbox) -> None:
        self.llm = llm_client
        self.toolbox = toolbox
        self._version_counter = 0

    def next_version(self) -> int:
        self._version_counter += 1
        return self._version_counter

    @abstractmethod
    def run_standalone(self, payload: dict[str, Any]) -> tuple[Any, list[Any]]:
        """Execute the agent's independent verifiable task on a given JSON input."""
