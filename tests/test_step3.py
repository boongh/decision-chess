"""Unit and end-to-end mocked tests for Milestone 3 (Steps 2-3 adaptive tournament)."""

from __future__ import annotations

import random
from pathlib import Path

import chess
import pytest

from decision_chess.bots.base import BotAdapter, MoveResult
from decision_chess.bots.local import BotSpec, UniformRandomBot
from decision_chess.bots.openrouter import DecisionAPIError, ModelSpec
from decision_chess.openings import Opening
from decision_chess.probes import ProbePosition
from decision_chess.rating import PairSummary, PlayerRating, SolveResult
from decision_chess.storage import BenchmarkStore, GameRecord, ProbeRecord
from decision_chess.tournament import (
    TournamentConfig,
    estimate_initial_elos_from_probes,
    fisher_info,
    pick_adaptive_matchups,
    plan_color_paired_tasks,
    run_adaptive_tournament,
)


def test_fisher_info_and_adaptive_matchup_picker() -> None:
    assert fisher_info(1000.0, 1000.0) == pytest.approx(0.25)
    assert fisher_info(1000.0, 1000.0) > fisher_info(1000.0, 1200.0) > fisher_info(1000.0, 1600.0)

    solve = SolveResult(
        ratings=[
            PlayerRating("a_1320", 1320.0, 1320, 1320, 0.0, 100, 50, 0, 50, 50.0, 0.0, True),
            PlayerRating("a_800", 800.0, 760, 840, 20.0, 100, 50, 0, 50, 50.0, 0.0, False),
            PlayerRating("a_200", 200.0, 150, 250, 25.0, 100, 50, 0, 50, 50.0, 0.0, False),
            # Model near 800 with wide SE -> should pair with a_800 (not 1320 or 200).
            PlayerRating("m_mid", 790.0, 620, 960, 85.0, 6, 3, 0, 3, 50.0, 0.0, False),
            # Model already converged (SE <= 50 and games >= 12) -> should be skipped.
            PlayerRating("m_done", 1290.0, 1220, 1360, 35.0, 16, 8, 0, 8, 50.0, 0.0, False),
        ],
        white_advantage_elo=0.0,
        total_games=322,
        pair_summaries=[PairSummary("a_800", "m_mid", 2, 1, 0, 1, 50.0)],
    )

    matchups = pick_adaptive_matchups(
        model_ids=["m_mid", "m_done"],
        anchor_ids=["a_1320", "a_800", "a_200"],
        solve_result=solve,
        target_se=50.0,
        min_games_per_model=12,
        max_games_per_model=30,
    )
    assert matchups == [("m_mid", "a_800")]

    # Undefeated-vs-anchors peer cluster that drew each other must jump up to a higher anchor.
    unbounded_solve = SolveResult(
        ratings=[
            PlayerRating("a_1320", 1320.0, 1320, 1320, 0.0, 100, 50, 0, 50, 50.0, 0.0, True),
            PlayerRating("a_900", 900.0, 860, 940, 20.0, 100, 50, 0, 50, 50.0, 0.0, False),
            PlayerRating("a_700", 700.0, 660, 740, 20.0, 100, 50, 0, 50, 50.0, 0.0, False),
            PlayerRating("a_500", 500.0, 460, 540, 20.0, 100, 50, 0, 50, 50.0, 0.0, False),
            PlayerRating("m_a", 2500.0, 2200, 2700, 120.0, 6, 4, 2, 0, 83.3, 33.3, False),
            PlayerRating("m_b", 2500.0, 2200, 2700, 120.0, 6, 4, 2, 0, 83.3, 33.3, False),
        ],
        white_advantage_elo=0.0,
        total_games=406,
        pair_summaries=[
            PairSummary("m_a", "a_500", 4, 4, 0, 0, 100.0),
            PairSummary("m_b", "a_500", 4, 4, 0, 0, 100.0),
            PairSummary("m_a", "m_b", 2, 0, 2, 0, 50.0),
        ],
    )
    bracket_matchups = pick_adaptive_matchups(
        model_ids=["m_a", "m_b"],
        anchor_ids=["a_500", "a_700", "a_900", "a_1320"],
        solve_result=unbounded_solve,
        target_se=50.0,
        min_games_per_model=12,
        max_games_per_model=30,
    )
    assert set(bracket_matchups) == {("m_a", "a_900"), ("m_b", "a_900")}


def test_probe_elo_interpolation_and_pairing_dedup(tmp_path: Path) -> None:
    probes = [
        ProbePosition("probe_001", chess.STARTING_FEN, "e2e4", 55.0, {"e2e4": 55.0}, 0, "op_0001")
    ]
    anchor_elos = {"a_strong": 1320.0, "a_weak": 120.0}

    with BenchmarkStore(tmp_path / "interp.db") as store:
        store.save_probe(ProbeRecord("p1", "fen_uci_v1", "a_strong", "probe_001", 101, "e2e4", 4.0, 10.0))
        store.save_probe(ProbeRecord("p2", "fen_uci_v1", "a_weak", "probe_001", 101, "e2e4", 20.0, 10.0))
        # Model halfway in Win% drop (12.0) -> halfway in Elo (720.0).
        store.save_probe(ProbeRecord("p3", "ascii_san_v1", "m_half", "probe_001", 101, "e2e4", 12.0, 50.0))

        est = estimate_initial_elos_from_probes(
            store, probes, anchor_elos, ["m_half", "m_unprobed"], track="ascii_san_v1"
        )
        assert est["m_half"] == pytest.approx(720.0)
        assert est["m_unprobed"] in (120.0, 1320.0)

    openings = [
        Opening(f"op_{i:04d}", chess.STARTING_FEN, [], 0) for i in range(1, 6)
    ]
    existing: set[tuple[str, str, str]] = set()
    t1 = plan_color_paired_tasks(
        "m1", "a1", openings, pairs=2, stage="step2_initial", track="ascii_san_v1", existing_keys=existing, seed=1
    )
    assert len(t1) == 4
    assert len(existing) == 4
    # Calling again draws disjoint openings.
    t2 = plan_color_paired_tasks(
        "m1", "a1", openings, pairs=2, stage="step3_refine", track="ascii_san_v1", existing_keys=existing, seed=1
    )
    assert len(t2) == 4
    assert {t.opening_id for t in t1}.isdisjoint({t.opening_id for t in t2})


class _PaidMockBot(BotAdapter):
    """Fast deterministic random bot that bills a fixed cost per move (or optionally fails)."""

    def __init__(self, bot_id: str, cost_per_ply: float = 0.001, fail: bool = False) -> None:
        super().__init__(bot_id)
        self.cost_per_ply = cost_per_ply
        self.fail = fail

    def select_move(
        self,
        board: chess.Board,
        legal_moves: list[chess.Move],
        rng: random.Random,
    ) -> MoveResult:
        if self.fail:
            raise DecisionAPIError("simulated upstream outage")
        return MoveResult(move=rng.choice(legal_moves), latency_ms=2.0, cost_usd=self.cost_per_ply)


def _seed_fake_step0_games(store: BenchmarkStore) -> None:
    """Seed minimal connected Step 0 anchor games so tournament solver can anchor cleanly."""
    gid = 0
    for op_i in range(6):
        for w, b, res in (
            ("sf_anchor_1320", "a_mid", "1-0"),
            ("a_mid", "sf_anchor_1320", "1/2-1/2"),
            ("a_mid", "a_low", "1-0"),
            ("a_low", "a_mid", "1/2-1/2"),
        ):
            gid += 1
            store.save_game(
                GameRecord(
                    game_id=f"s0_{gid}",
                    stage="step0_anchor",
                    track="local",
                    white_id=w,
                    black_id=b,
                    opening_id=f"op_{op_i:04d}",
                    start_fen=chess.STARTING_FEN,
                    result=res,
                    termination_reason="checkmate" if res != "1/2-1/2" else "ply_cap",
                    ply_count=30,
                    pgn=f'[White "{w}"]\n[Black "{b}"]\n[Result "{res}"]\n\n{res}',
                )
            )


def test_adaptive_tournament_end_to_end_and_budget_guard(tmp_path: Path) -> None:
    local_specs = [
        BotSpec("a_low", "uniform_random"),
        BotSpec("a_mid", "uniform_random"),
        BotSpec("sf_anchor_1320", "uniform_random", anchor_elo=1320.0),
    ]
    model_specs = [
        ModelSpec("m_good", "mock/good"),
        ModelSpec("m_peer", "mock/peer"),
        ModelSpec("m_broken", "mock/broken"),
    ]
    openings = [Opening(f"op_{i:04d}", chess.STARTING_FEN, [], 0) for i in range(1, 31)]

    def factory(bot_id: str) -> BotAdapter:
        if bot_id == "m_broken":
            return _PaidMockBot(bot_id, fail=True)
        if bot_id.startswith("m_"):
            return _PaidMockBot(bot_id, cost_per_ply=0.0005)
        return UniformRandomBot(bot_id)

    cfg = TournamentConfig(
        track="ascii_san_v1",
        anchor_bot_id="sf_anchor_1320",
        anchor_elo=1320.0,
        seed_pairs=1,
        peer_pairs=1,
        refine_rounds=1,
        refine_pairs=1,
        min_games_per_model=4,
        max_games_per_model=10,
        max_cost_usd=5.0,
        max_plies=12,
        concurrency=3,
        seed=99,
    )

    with BenchmarkStore(tmp_path / "tourn.db") as store:
        _seed_fake_step0_games(store)
        report = run_adaptive_tournament(
            local_specs=local_specs,
            model_specs=model_specs,
            openings=openings,
            stockfish_path=Path(".bin/stockfish"),
            store=store,
            config=cfg,
            custom_bot_factory=factory,
        )

        assert report.games_played > 0
        # Broken model failures are caught cleanly without crashing healthy models.
        assert report.games_failed > 0
        assert report.total_cost_usd > 0.0
        assert report.solve_result is not None

        solved_ids = {r.bot_id for r in report.solve_result.ratings}
        assert {"sf_anchor_1320", "m_good", "m_peer"}.issubset(solved_ids)
        assert "m_broken" not in solved_ids

        telemetry = store.ply_telemetry_by_bot(track="ascii_san_v1")
        assert telemetry["m_good"]["total_cost_usd"] > 0.0

        # Tight budget guard stops immediately when spend threshold is already crossed.
        tight_cfg = TournamentConfig(
            track="ascii_san_v1",
            seed_pairs=1,
            peer_pairs=0,
            refine_rounds=3,
            max_cost_usd=0.001,
            max_plies=12,
            concurrency=1,
            seed=100,
        )
        budget_report = run_adaptive_tournament(
            local_specs=local_specs,
            model_specs=[ModelSpec("m_good", "mock/good")],
            openings=openings,
            stockfish_path=Path(".bin/stockfish"),
            store=store,
            config=tight_cfg,
            custom_bot_factory=factory,
        )
        assert budget_report.stopped_reason == "budget_reached"
