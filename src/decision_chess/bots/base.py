"""Abstract bot interface shared by local engines and decision models."""

from __future__ import annotations

import random
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Self

import chess


@dataclass(slots=True)
class MoveResult:
    """Output of a single move selection."""

    move: chess.Move
    latency_ms: float
    probs: dict[str, float] | None = None
    cost_usd: float = 0.0
    meta: dict[str, Any] = field(default_factory=dict)


class BotAdapter(ABC):
    """Standardized chess player interface with warm subprocess lifecycle.

    The match runner owns deterministic shuffling of ``legal_moves`` so that
    option-order handling stays uniform across all bots and models.
    """

    def __init__(self, bot_id: str) -> None:
        self.bot_id = bot_id

    def __enter__(self) -> Self:
        self.open()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def open(self) -> None:
        """Acquire any long-lived resources (e.g., engine subprocesses)."""

    def close(self) -> None:
        """Release any long-lived resources."""

    @abstractmethod
    def select_move(
        self,
        board: chess.Board,
        legal_moves: list[chess.Move],
        rng: random.Random,
    ) -> MoveResult:
        """Choose one move from ``legal_moves`` for the given ``board``."""
