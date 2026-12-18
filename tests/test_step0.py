"""Unit and integration tests for Milestone 1 (Step 0 local calibration engine)."""

from __future__ import annotations

import math
import sqlite3
from pathlib import Path

import chess
import numpy as np
import pytest

from decision_chess.bots.local import (
    BotSpec,
    NoisyBot,
    RankSkewBot,
    UCIBot,
    UniformRandomBot,
    rank_distribution,
)
from decision_chess.openings import Opening
from decision_chess.rating import export_pgn, solve_elo
from decision_chess.runner import (
    MatchTask,
    plan_banded_ladder_tasks,
    play_game,
    run_match_tasks,
)
from decision_chess.storage import BenchmarkStore, GameRecord

STOCKFISH_BIN = Path(__file__).resolve().parent.parent / ".bin" / "stockfish"


def test_rank_distribution_properties() -> None:
    # beta = 0 -> exact uniform
    u = rank_distribution(10, beta=0.0, decay="exp")
    assert len(u) == 10
    assert math.isclose(sum(u), 1.0, rel_tol=1e-12)
    assert all(math.isclose(p, 0.1, rel_tol=1e-12) for p in u)

    # exp decay strictly decreases with rank and sharpens as beta grows
    p_low = rank_distribution(10, beta=0.2, decay="exp")
    p_high = rank_distribution(10, beta=1.5, decay="exp")
    assert math.isclose(sum(p_low), 1.0, rel_tol=1e-12)
    assert all(p_low[i] > p_low[i + 1] for i in range(9))
    assert p_high[0] > p_low[0]

    # zipf decay strictly decreases and sums to 1
    z = rank_distribution(8, beta=1.2, decay="zipf")
    assert math.isclose(sum(z), 1.0, rel_tol=1e-12)
    assert all(z[i] > z[i + 1] for i in range(7))


def test_play_game_deterministic_and_ply_cap() -> None:
    task = MatchTask(
        stage="step0_anchor",
        track="local",
        opening_id="op_0001",
        start_fen=chess.STARTING_FEN,
        white_id="rand_a",
        black_id="rand_b",
        max_plies=12,
        log_plies=True,
        seed=123,
    )
    rec1, plies1 = play_game(UniformRandomBot("rand_a"), UniformRandomBot("rand_b"), task)
    rec2, plies2 = play_game(UniformRandomBot("rand_a"), UniformRandomBot("rand_b"), task)

    assert rec1.game_id == rec2.game_id
    assert rec1.pgn == rec2.pgn
    assert rec1.result == rec2.result
    assert len(plies1) == rec1.ply_count <= 12
    assert [p.chosen_uci for p in plies1] == [p.chosen_uci for p in plies2]


def test_store_deduplication_and_banded_planner(tmp_path: Path) -> None:
    openings = [
        Opening(opening_id=f"op_{i:04d}", fen=chess.STARTING_FEN, moves_uci=[], eval_cp=0)
        for i in range(1, 11)
    ]
    bot_ids = ["b0", "b1", "b2", "b3"]

    # radius=2 with 4 bots: pairs (0,1),(0,2),(1,2),(1,3),(2,3) = 5 matchups * 3 openings * 2 colors = 30 games
    tasks = plan_banded_ladder_tasks(
        bot_ids, openings, neighbor_radius=2, pairs_per_matchup=3, seed=7
    )
    assert len(tasks) == 30

    db_path = tmp_path / "bench.db"
    specs = [BotSpec(bot_id=b, kind="uniform_random") for b in bot_ids]
    with BenchmarkStore(db_path) as store:
        run_match_tasks(tasks[:6], specs, STOCKFISH_BIN, store, workers=1)
        existing = store.existing_game_keys(stage="step0_anchor", track="local")
        assert len(existing) == 6

        # Re-planning skips the 6 already-completed games.
        remaining = plan_banded_ladder_tasks(
            bot_ids,
            openings,
            neighbor_radius=2,
            pairs_per_matchup=3,
            seed=7,
            existing_keys=existing,
        )
        assert len(remaining) == 24

        # Duplicate insert is rejected by SQLite UNIQUE constraint.
        dup_rec = store.fetch_games()[0]
        with pytest.raises(sqlite3.IntegrityError):
            store.save_game(dup_rec)


def test_elo_solver_recovers_synthetic_ratings(tmp_path: Path) -> None:
    true_elos = {
        "anchor": 1320.0,
        "mid": 1120.0,
        "weak": 920.0,
    }
    true_white_adv = 30.0
    rng = np.random.default_rng(12345)

    games: list[GameRecord] = []
    pairs = [("anchor", "mid"), ("mid", "weak"), ("anchor", "weak")]
    gid = 0
    for a, b in pairs:
        for op_idx in range(150):
            for w, bl in ((a, b), (b, a)):
                gid += 1
                diff = true_elos[w] - true_elos[bl] + true_white_adv
                p_win = 1.0 / (1.0 + 10.0 ** (-diff / 400.0))
                res = "1-0" if rng.random() < p_win else "0-1"
                games.append(
                    GameRecord(
                        game_id=f"g_{gid}",
                        stage="step0_anchor",
                        track="local",
                        white_id=w,
                        black_id=bl,
                        opening_id=f"op_{op_idx:04d}",
                        start_fen=chess.STARTING_FEN,
                        result=res,
                        termination_reason="checkmate",
                        ply_count=40,
                        pgn=f'[White "{w}"]\n[Black "{bl}"]\n[Result "{res}"]\n\n{res}',
                    )
                )

    solved = solve_elo(games, fixed_ratings={"anchor": 1320.0}, n_bootstrap=100, seed=9)
    by_id = {r.bot_id: r for r in solved.ratings}

    assert by_id["anchor"].elo == 1320.0
    assert by_id["anchor"].is_fixed
    assert abs(by_id["mid"].elo - 1120.0) < 40.0
    assert abs(by_id["weak"].elo - 920.0) < 50.0
    assert by_id["mid"].ci_low <= 1120.0 <= by_id["mid"].ci_high
    assert by_id["weak"].ci_low <= 920.0 <= by_id["weak"].ci_high
    assert abs(solved.white_advantage_elo - true_white_adv) < 30.0
    assert by_id["mid"].ci_low < by_id["mid"].elo < by_id["mid"].ci_high

    pgn_path = tmp_path / "export.pgn"
    n_exported = export_pgn(games, pgn_path)
    assert n_exported == len(games)
    assert pgn_path.read_text(encoding="utf-8").count('[Result "') == len(games)


@pytest.mark.skipif(not STOCKFISH_BIN.exists(), reason="Local .bin/stockfish not installed")
def test_stockfish_uci_and_rank_skew_live() -> None:
    task = MatchTask(
        stage="step0_anchor",
        track="local",
        opening_id="op_live",
        start_fen=chess.STARTING_FEN,
        white_id="sf_anchor_1320",
        black_id="sf_skew_b0.50",
        max_plies=20,
        log_plies=True,
        seed=42,
    )
    anchor = UCIBot(
        "sf_anchor_1320",
        STOCKFISH_BIN,
        uci_options={"Threads": 1, "Hash": 16, "UCI_LimitStrength": True, "UCI_Elo": 1320},
        limit=chess.engine.Limit(time=0.02),
    )
    skew = RankSkewBot(
        "sf_skew_b0.50",
        STOCKFISH_BIN,
        beta=0.50,
        limit=chess.engine.Limit(depth=3),
    )
    noisy = NoisyBot("noisy_test", UniformRandomBot("u"), noise_p=0.5)
    with anchor, skew, noisy:
        rec, plies = play_game(anchor, skew, task)
        assert rec.ply_count > 0
        assert rec.result in ("1-0", "0-1", "1/2-1/2")
        assert any(p.probs is not None for p in plies if p.bot_id == "sf_skew_b0.50")


@pytest.mark.skipif(not STOCKFISH_BIN.exists(), reason="Local .bin/stockfish not installed")
def test_multiprocess_worker_shutdown_clean(tmp_path: Path) -> None:
    specs = [
        BotSpec(bot_id="uniform_random", kind="uniform_random"),
        BotSpec(
            bot_id="sf_skew_b0.50",
            kind="rank_skew",
            params={"beta": 0.50, "limit": {"depth": 2}},
        ),
    ]
    tasks = [
        MatchTask(
            stage="step0_anchor",
            track="local",
            opening_id=f"op_{i:04d}",
            start_fen=chess.STARTING_FEN,
            white_id="sf_skew_b0.50",
            black_id="uniform_random",
            max_plies=16,
            seed=i,
        )
        for i in range(4)
    ]
    with BenchmarkStore(tmp_path / "mp.db") as store:
        recs = run_match_tasks(tasks, specs, STOCKFISH_BIN, store, workers=2)
        assert len(recs) == 4
        assert len(store.fetch_games()) == 4
