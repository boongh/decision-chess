"""Bot adapter interfaces and local chess engine implementations."""

from decision_chess.bots.base import BotAdapter, MoveResult
from decision_chess.bots.local import (
    BotSpec,
    NoisyBot,
    RankSkewBot,
    UCIBot,
    UniformRandomBot,
    build_bot,
    load_bot_specs,
)
from decision_chess.bots.openrouter import (
    DecisionAPIError,
    DecisionModelBot,
    ModelSpec,
    OpenRouterDecisionsClient,
    load_model_specs,
)

__all__ = [
    "BotAdapter",
    "BotSpec",
    "DecisionAPIError",
    "DecisionModelBot",
    "ModelSpec",
    "MoveResult",
    "NoisyBot",
    "OpenRouterDecisionsClient",
    "RankSkewBot",
    "UCIBot",
    "UniformRandomBot",
    "build_bot",
    "load_bot_specs",
    "load_model_specs",
]
