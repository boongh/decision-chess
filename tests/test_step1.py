"""Unit tests for Milestone 2 (OpenRouter client, board tracks, and Step 1 probes)."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import chess
import httpx
import pytest

from decision_chess.bots.base import BotAdapter, MoveResult
from decision_chess.bots.openrouter import (
    DecisionAPIError,
    DecisionModelBot,
    OpenRouterDecisionsClient,
    load_model_specs,
    resolve_env_key,
)
from decision_chess.probes import (
    ProbePosition,
    cp_to_win_pct,
    run_probe_suite,
    summarize_probes,
)
from decision_chess.representations import format_position
from decision_chess.storage import BenchmarkStore

MODELS_YAML = Path(__file__).resolve().parent.parent / "configs" / "models.yaml"


def test_format_position_preserves_shuffle_and_tracks() -> None:
    board = chess.Board()
    legal = list(board.legal_moves)
    rng = random.Random(77)
    rng.shuffle(legal)

    p_uci = format_position(board, legal, track="fen_uci_v1")
    assert list(p_uci.criteria.keys()) == [m.uci() for m in legal]
    assert all(k == v for k, v in p_uci.criteria.items())
    assert "FEN:" in p_uci.state

    p_san = format_position(board, legal, track="ascii_san_v1")
    assert list(p_san.criteria.keys()) == [board.san(m) for m in legal]
    assert "a b c d e f g h" in p_san.state
    for label, mv in p_san.label_to_move.items():
        assert board.san(mv) == label


def test_openrouter_client_and_decision_bot_mocked() -> None:
    captured_payloads: list[dict] = []
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        body = json.loads(request.content.decode("utf-8"))
        captured_payloads.append(body)
        # Simulate one transient 429 before succeeding.
        if calls["n"] == 1:
            return httpx.Response(429, headers={"Retry-After": "0"}, text="rate limited")

        options = list(body["questions"]["best_move"]["criteria"].keys())
        chosen = options[0]
        probs = {opt: (0.7 if opt == chosen else 0.3 / max(1, len(options) - 1)) for opt in options}
        return httpx.Response(
            200,
            json={
                "id": "dec-test-1",
                "model": body["model"],
                "provider": "MockProvider",
                "answers": {
                    "best_move": {
                        "type": "choice",
                        "choice": chosen,
                        "probabilities": probs,
                        "confidence": 0.91,
                    }
                },
                "usage": {
                    "input_tokens": 120,
                    "output_tokens": 0,
                    "cost": 0.000012,
                },
            },
        )

    client = OpenRouterDecisionsClient(api_key="test-key", max_retries=2)
    client._client = httpx.Client(transport=httpx.MockTransport(handler))

    bot = DecisionModelBot("mock_model", "perplexity/pplx-decider-v1.3:free", track="ascii_san_v1", client=client)
    board = chess.Board()
    legal = list(board.legal_moves)
    res = bot.select_move(board, legal, random.Random(1))

    assert calls["n"] == 2
    assert res.move == legal[0]
    assert res.cost_usd == pytest.approx(0.000012)
    assert res.probs is not None
    # Probabilities must be normalized to UCI keys even under ascii_san_v1 track.
    assert set(res.probs.keys()) == {m.uci() for m in legal}
    assert res.probs[legal[0].uci()] == pytest.approx(0.7)
    client.close()


def test_openrouter_client_refusal_raises() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"answers": {"best_move": {"type": "refusal", "reason": "policy"}}},
        )

    client = OpenRouterDecisionsClient(api_key="test-key", max_retries=0)
    client._client = httpx.Client(transport=httpx.MockTransport(handler))
    with pytest.raises(DecisionAPIError, match="refused"):
        client.decide_choice(
            model="test/model",
            state="FEN: ...",
            instructions="Pick best move.",
            criteria={"e2e4": "e2e4", "d2d4": "d2d4"},
        )
    client.close()


class _FirstOptionBot(BotAdapter):
    """Picks index 0 of whatever shuffled legal_moves it receives (maximizes order-flip bias)."""

    def select_move(
        self,
        board: chess.Board,
        legal_moves: list[chess.Move],
        rng: random.Random,
    ) -> MoveResult:
        return MoveResult(move=legal_moves[0], latency_ms=1.0, cost_usd=0.0)


class _AlwaysBestBot(BotAdapter):
    """Always picks a specific move regardless of option order (0% order-flip rate)."""

    def __init__(self, bot_id: str, best_map: dict[str, str]) -> None:
        super().__init__(bot_id)
        self.best_map = best_map

    def select_move(
        self,
        board: chess.Board,
        legal_moves: list[chess.Move],
        rng: random.Random,
    ) -> MoveResult:
        target = self.best_map[board.fen()]
        mv = next(m for m in legal_moves if m.uci() == target)
        return MoveResult(move=mv, latency_ms=1.0, cost_usd=0.0)


def test_lichess_win_pct_and_probe_runner_flip_rate(tmp_path: Path) -> None:
    assert cp_to_win_pct(0.0) == pytest.approx(50.0)
    assert cp_to_win_pct(300.0) + cp_to_win_pct(-300.0) == pytest.approx(100.0)
    assert cp_to_win_pct(500.0) > 80.0

    board = chess.Board()
    legal_ucis = [m.uci() for m in board.legal_moves]
    best_uci = legal_ucis[0]
    move_wins = {u: (55.0 if u == best_uci else 40.0) for u in legal_ucis}
    probes = [
        ProbePosition(
            position_id="probe_001",
            fen=board.fen(),
            best_uci=best_uci,
            best_win_pct=55.0,
            move_win_pcts=move_wins,
            ply_from_start=0,
            source_opening="op_0001",
        )
    ]

    biased = _FirstOptionBot("position_biased")
    perfect = _AlwaysBestBot("oracle", {board.fen(): best_uci})

    with BenchmarkStore(tmp_path / "probes.db") as store:
        created = run_probe_suite(
            [biased, perfect], probes, store, track="fen_uci_v1", shuffle_seeds=(101, 202)
        )
        assert len(created) == 4
        # Second run is crash-resumable (0 new trials).
        created_again = run_probe_suite(
            [biased, perfect], probes, store, track="fen_uci_v1", shuffle_seeds=(101, 202)
        )
        assert len(created_again) == 0

        records = store.fetch_probes(track="fen_uci_v1")
        summaries = {s.bot_id: s for s in summarize_probes(records, probes)}

    assert math.isclose(summaries["oracle"].mean_win_pct_drop, 0.0, abs_tol=1e-6)
    assert summaries["oracle"].top1_pct == pytest.approx(100.0)
    assert summaries["oracle"].order_flip_rate == pytest.approx(0.0)
    assert summaries["position_biased"].order_flip_rate == pytest.approx(100.0)


def test_models_yaml_loads_free_and_all() -> None:
    all_models = load_model_specs(MODELS_YAML)
    free_models = load_model_specs(MODELS_YAML, free_only=True)
    assert len(all_models) >= 15
    assert len(free_models) >= 4
    assert all(m.free for m in free_models)


def test_resolve_env_key_from_dotenv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TEST_DECISION_KEY", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text('# comment\nexport TEST_DECISION_KEY="dummy_val_123"\n', encoding="utf-8")
    assert resolve_env_key("TEST_DECISION_KEY", env_path=env_file) == "dummy_val_123"
    monkeypatch.setenv("TEST_DECISION_KEY", "override_env")
    assert resolve_env_key("TEST_DECISION_KEY", env_path=env_file) == "override_env"
