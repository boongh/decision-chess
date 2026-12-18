"""Local chess bot adapters: UCIBot, RankSkewBot, UniformRandomBot, NoisyBot."""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import chess
import chess.engine
import yaml

from decision_chess.bots.base import BotAdapter, MoveResult


@dataclass(frozen=True, slots=True)
class BotSpec:
    """Serializable configuration for constructing a local BotAdapter."""

    bot_id: str
    kind: str  # "uci" | "rank_skew" | "uniform_random" | "noisy"
    params: dict[str, Any] = field(default_factory=dict)
    description: str = ""
    anchor_elo: float | None = None


def _build_limit(params: dict[str, Any]) -> chess.engine.Limit:
    kwargs: dict[str, Any] = {}
    for key in ("time", "depth", "nodes"):
        if params.get(key) is not None:
            kwargs[key] = params[key]
    if not kwargs:
        kwargs["nodes"] = 5000
    return chess.engine.Limit(**kwargs)


class UniformRandomBot(BotAdapter):
    """Picks a legal move uniformly at random."""

    def select_move(
        self,
        board: chess.Board,
        legal_moves: list[chess.Move],
        rng: random.Random,
    ) -> MoveResult:
        t0 = time.perf_counter()
        move = rng.choice(legal_moves)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        p = 1.0 / len(legal_moves)
        probs = {m.uci(): p for m in legal_moves}
        return MoveResult(move=move, latency_ms=latency_ms, probs=probs)


class UCIBot(BotAdapter):
    """Wraps a UCI chess engine (e.g., Stockfish, Lc0, Maia-1 via Lc0)."""

    def __init__(
        self,
        bot_id: str,
        engine_path: str | Path,
        uci_options: dict[str, Any] | None = None,
        limit: chess.engine.Limit | None = None,
    ) -> None:
        super().__init__(bot_id)
        self.engine_path = str(engine_path)
        self.uci_options = dict(uci_options or {})
        self.limit = limit or chess.engine.Limit(time=0.05)
        self._engine: chess.engine.SimpleEngine | None = None

    def open(self) -> None:
        if self._engine is not None:
            return
        engine = chess.engine.SimpleEngine.popen_uci(self.engine_path)
        if self.uci_options:
            engine.configure(self.uci_options)
        self._engine = engine

    def close(self) -> None:
        if self._engine is not None:
            try:
                self._engine.quit()
            finally:
                self._engine = None

    def select_move(
        self,
        board: chess.Board,
        legal_moves: list[chess.Move],
        rng: random.Random,
    ) -> MoveResult:
        if self._engine is None:
            self.open()
        assert self._engine is not None

        t0 = time.perf_counter()
        if len(legal_moves) == 1:
            return MoveResult(
                move=legal_moves[0],
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        play_result = self._engine.play(board, self.limit)
        if play_result.move is None or play_result.move not in legal_moves:
            raise RuntimeError(
                f"UCIBot {self.bot_id} returned invalid move {play_result.move!r} "
                f"for FEN {board.fen()}"
            )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return MoveResult(move=play_result.move, latency_ms=latency_ms)


def rank_distribution(num_moves: int, beta: float, decay: str = "exp") -> list[float]:
    """Compute normalized probabilities over 1-indexed ranks 1..num_moves.

    - ``decay="exp"``: P(r) proportional to exp(-beta * (r - 1)).
      ``beta == 0`` gives exact uniform random; larger ``beta`` skews toward rank 1.
    - ``decay="zipf"``: P(r) proportional to r^(-beta).
      ``beta == 0`` gives exact uniform random; larger ``beta`` skews toward rank 1.
    """
    if num_moves <= 0:
        raise ValueError("num_moves must be positive")
    if beta < 0:
        raise ValueError(f"beta must be >= 0, got {beta}")
    if beta == 0.0:
        p = 1.0 / num_moves
        return [p] * num_moves

    if decay == "exp":
        raw = [math.exp(-beta * r) for r in range(num_moves)]
    elif decay == "zipf":
        raw = [(r + 1) ** (-beta) for r in range(num_moves)]
    else:
        raise ValueError(f"Unknown decay mode: {decay!r}")

    total = sum(raw)
    return [w / total for w in raw]


class RankSkewBot(BotAdapter):
    """Ranks all legal moves with Stockfish MultiPV and samples with controllable rank skew.

    Uses full-strength fixed-budget Stockfish (without UCI_LimitStrength) so the
    best-to-worst move ordering is clean and reproducible, then samples rank r
    from ``rank_distribution(k, beta, decay)``.
    """

    def __init__(
        self,
        bot_id: str,
        engine_path: str | Path,
        beta: float,
        decay: str = "exp",
        limit: chess.engine.Limit | None = None,
        uci_options: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(bot_id)
        self.engine_path = str(engine_path)
        self.beta = float(beta)
        self.decay = decay
        self.limit = limit or chess.engine.Limit(depth=5)
        self.uci_options = {"Threads": 1, "Hash": 16, **(uci_options or {})}
        self._engine: chess.engine.SimpleEngine | None = None

    def open(self) -> None:
        if self._engine is not None:
            return
        engine = chess.engine.SimpleEngine.popen_uci(self.engine_path)
        if self.uci_options:
            engine.configure(self.uci_options)
        self._engine = engine

    def close(self) -> None:
        if self._engine is not None:
            try:
                self._engine.quit()
            finally:
                self._engine = None

    def _rank_moves(self, board: chess.Board, legal_moves: list[chess.Move]) -> list[chess.Move]:
        assert self._engine is not None
        infos = self._engine.analyse(board, self.limit, multipv=len(legal_moves))
        if isinstance(infos, dict):
            infos = [infos]

        # Sort by explicit multipv rank (1-indexed) to be resilient to output ordering.
        infos_sorted = sorted(infos, key=lambda info: info.get("multipv", 9999))
        ranked: list[chess.Move] = []
        seen: set[chess.Move] = set()
        legal_set = set(legal_moves)
        for info in infos_sorted:
            pv = info.get("pv")
            if not pv:
                continue
            mv = pv[0]
            if mv in legal_set and mv not in seen:
                ranked.append(mv)
                seen.add(mv)

        # Append any legal move omitted by shallow pruning at the tail.
        for mv in legal_moves:
            if mv not in seen:
                ranked.append(mv)
                seen.add(mv)
        return ranked

    def select_move(
        self,
        board: chess.Board,
        legal_moves: list[chess.Move],
        rng: random.Random,
    ) -> MoveResult:
        t0 = time.perf_counter()
        if len(legal_moves) == 1:
            mv = legal_moves[0]
            return MoveResult(
                move=mv,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                probs={mv.uci(): 1.0},
                meta={"picked_rank": 1, "num_moves": 1},
            )

        if self.beta == 0.0:
            mv = rng.choice(legal_moves)
            p = 1.0 / len(legal_moves)
            return MoveResult(
                move=mv,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                probs={m.uci(): p for m in legal_moves},
                meta={"picked_rank": None, "num_moves": len(legal_moves)},
            )

        if self._engine is None:
            self.open()

        ranked = self._rank_moves(board, legal_moves)
        weights = rank_distribution(len(ranked), self.beta, self.decay)
        picked_idx = rng.choices(range(len(ranked)), weights=weights, k=1)[0]
        chosen = ranked[picked_idx]
        latency_ms = (time.perf_counter() - t0) * 1000.0
        probs = {mv.uci(): round(w, 6) for mv, w in zip(ranked, weights, strict=True)}
        return MoveResult(
            move=chosen,
            latency_ms=latency_ms,
            probs=probs,
            meta={"picked_rank": picked_idx + 1, "num_moves": len(ranked)},
        )


class NoisyBot(BotAdapter):
    """Wraps any BotAdapter and replaces its move with a uniform random move with prob p."""

    def __init__(self, bot_id: str, base_bot: BotAdapter, noise_p: float) -> None:
        super().__init__(bot_id)
        if not 0.0 <= noise_p <= 1.0:
            raise ValueError(f"noise_p must be in [0, 1], got {noise_p}")
        self.base_bot = base_bot
        self.noise_p = float(noise_p)

    def open(self) -> None:
        self.base_bot.open()

    def close(self) -> None:
        self.base_bot.close()

    def select_move(
        self,
        board: chess.Board,
        legal_moves: list[chess.Move],
        rng: random.Random,
    ) -> MoveResult:
        t0 = time.perf_counter()
        if rng.random() < self.noise_p:
            mv = rng.choice(legal_moves)
            return MoveResult(
                move=mv,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                meta={"noisy_override": True},
            )
        res = self.base_bot.select_move(board, legal_moves, rng)
        res.meta["noisy_override"] = False
        return res


def build_bot(spec: BotSpec, stockfish_path: str | Path) -> BotAdapter:
    """Instantiate a concrete BotAdapter from a serializable BotSpec."""
    sf_path = Path(stockfish_path)
    p = spec.params
    if spec.kind == "uniform_random":
        return UniformRandomBot(spec.bot_id)
    if spec.kind == "uci":
        engine_path = Path(p.get("engine_path", sf_path))
        return UCIBot(
            bot_id=spec.bot_id,
            engine_path=engine_path,
            uci_options=p.get("uci_options", {"Threads": 1, "Hash": 16}),
            limit=_build_limit(p.get("limit", {"time": 0.05})),
        )
    if spec.kind == "rank_skew":
        engine_path = Path(p.get("engine_path", sf_path))
        return RankSkewBot(
            bot_id=spec.bot_id,
            engine_path=engine_path,
            beta=float(p["beta"]),
            decay=str(p.get("decay", "exp")),
            limit=_build_limit(p.get("limit", {"depth": 5})),
            uci_options=p.get("uci_options"),
        )
    if spec.kind == "noisy":
        base_spec = BotSpec(
            bot_id=f"{spec.bot_id}__base",
            kind=p["base_kind"],
            params=p.get("base_params", {}),
        )
        base_bot = build_bot(base_spec, sf_path)
        return NoisyBot(spec.bot_id, base_bot=base_bot, noise_p=float(p["noise_p"]))
    raise ValueError(f"Unknown bot kind: {spec.kind!r}")


def load_bot_specs(config_path: str | Path) -> tuple[list[BotSpec], str]:
    """Load ordered ladder BotSpecs and the pinned anchor bot_id from YAML."""
    data = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    anchor_id = data["anchor_bot_id"]
    specs: list[BotSpec] = []
    for entry in data["bots"]:
        specs.append(
            BotSpec(
                bot_id=entry["bot_id"],
                kind=entry["kind"],
                params=entry.get("params", {}),
                description=entry.get("description", ""),
                anchor_elo=entry.get("anchor_elo"),
            )
        )
    if not any(s.bot_id == anchor_id for s in specs):
        raise ValueError(f"anchor_bot_id {anchor_id!r} not found in bots list")
    return specs, anchor_id
