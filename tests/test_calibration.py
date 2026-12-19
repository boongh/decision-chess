"""Unit and Stockfish integration tests for calibration metrics and depth-10 ply grading."""

from __future__ import annotations

import math
from pathlib import Path

import chess
import pytest

from decision_chess.calibration import (
    TurnSample,
    evaluate_calibration,
    grade_positions_parallel,
)
from decision_chess.storage import BenchmarkStore

STOCKFISH_BIN = Path(__file__).resolve().parent.parent / ".bin" / "stockfish"


def test_evaluate_calibration_perfect_vs_inverted_and_overconfident() -> None:
    # 4 moves with Stockfish Win%: m1=60 (best), m2=59 (good, 1% drop), m3=52 (8% drop), m4=30 (30% blunder)
    sf_wins = {"e2e4": 60.0, "d2d4": 59.0, "g1f3": 52.0, "a2a3": 30.0}

    samples = [
        # Perfect ranker & well-calibrated (puts 0.70 on best, 0.25 on 2nd, 0.05 on 3rd, 0 on blunder)
        TurnSample(
            bot_id="aligned_bot",
            track="ascii_san_v1",
            chosen_uci="e2e4",
            probs={"e2e4": 0.70, "d2d4": 0.25, "g1f3": 0.05, "a2a3": 0.00},
            move_win_pcts=sf_wins,
        ),
        # Inverted, wildly overconfident blunderer (puts 0.95 on blunder)
        TurnSample(
            bot_id="blunder_bot",
            track="ascii_san_v1",
            chosen_uci="a2a3",
            probs={"e2e4": 0.01, "d2d4": 0.01, "g1f3": 0.03, "a2a3": 0.95},
            move_win_pcts=sf_wins,
        ),
        # Uniform random baseline
        TurnSample(
            bot_id="uniform_bot",
            track="ascii_san_v1",
            chosen_uci="g1f3",
            probs={"e2e4": 0.25, "d2d4": 0.25, "g1f3": 0.25, "a2a3": 0.25},
            move_win_pcts=sf_wins,
        ),
    ]

    res = {s.bot_id: s for s in evaluate_calibration(samples)}

    al = res["aligned_bot"]
    assert al.spearman_rho == pytest.approx(1.0)
    assert al.kendall_tau == pytest.approx(1.0)
    assert al.ndcg_at_5 == pytest.approx(1.0)
    assert al.p_good == pytest.approx(95.0)
    assert al.p_blunder == pytest.approx(0.0)
    assert al.nll_best == pytest.approx(-math.log(0.70))
    assert al.good_move_acc == pytest.approx(100.0)
    assert al.overconf_gap_good == pytest.approx(-30.0)  # 70% conf vs 100% acc

    bl = res["blunder_bot"]
    assert bl.spearman_rho < -0.5
    assert bl.p_blunder == pytest.approx(95.0)
    assert bl.good_move_acc == pytest.approx(0.0)
    assert bl.overconf_gap_good == pytest.approx(95.0)
    assert bl.ece_top_good == pytest.approx(95.0)
    assert bl.nll_best > al.nll_best

    un = res["uniform_bot"]
    assert un.spearman_rho == pytest.approx(0.0)
    assert un.norm_entropy == pytest.approx(1.0)


@pytest.mark.skipif(not STOCKFISH_BIN.exists(), reason="Local .bin/stockfish not installed")
def test_grade_positions_parallel_caches_in_sqlite(tmp_path: Path) -> None:
    fens = [
        chess.STARTING_FEN,
        "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
    ]
    with BenchmarkStore(tmp_path / "evals.db") as store:
        ev1 = grade_positions_parallel(
            fens, stockfish_path=STOCKFISH_BIN, store=store, depth=4, workers=2
        )
        assert set(ev1.keys()) == set(fens)
        assert len(ev1[chess.STARTING_FEN].move_win_pcts) == 20

        # Second call loads directly from SQLite cache without error.
        ev2 = store.fetch_position_evals(depth=4, fens=fens)
        assert ev2[chess.STARTING_FEN].best_uci == ev1[chess.STARTING_FEN].best_uci
