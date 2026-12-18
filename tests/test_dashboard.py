"""Tests for the live SQLite dashboard server, active game tracking, and replay API."""

from __future__ import annotations

import threading
from pathlib import Path

import chess
import httpx

from decision_chess.bots.local import UniformRandomBot
from decision_chess.dashboard import DashboardDataProvider, create_dashboard_server
from decision_chess.runner import MatchTask, play_game
from decision_chess.storage import ActiveGameRecord, BenchmarkStore


def test_dashboard_http_endpoints_and_replay(tmp_path: Path) -> None:
    db_path = tmp_path / "dash.db"
    task = MatchTask(
        stage="step2_initial",
        track="ascii_san_v1",
        opening_id="op_0001",
        start_fen=chess.STARTING_FEN,
        white_id="model_alpha",
        black_id="sf_anchor_1320",
        max_plies=8,
        log_plies=True,
        seed=5,
    )
    rec, plies = play_game(
        UniformRandomBot("model_alpha"),
        UniformRandomBot("sf_anchor_1320"),
        task,
    )

    # Also seed one step0 anchor game so Elo solve anchors cleanly.
    s0_task = MatchTask(
        stage="step0_anchor",
        track="local",
        opening_id="op_0001",
        start_fen=chess.STARTING_FEN,
        white_id="sf_anchor_1320",
        black_id="uniform_random",
        max_plies=6,
        log_plies=False,
        seed=9,
    )
    s0_rec, _ = play_game(
        UniformRandomBot("sf_anchor_1320"),
        UniformRandomBot("uniform_random"),
        s0_task,
    )

    with BenchmarkStore(db_path) as store:
        store.save_game(s0_rec)
        store.save_game(rec, plies)
        store.upsert_active_game(
            ActiveGameRecord(
                game_id="g_live_test",
                stage="step3_refine",
                track="ascii_san_v1",
                white_id="model_alpha",
                black_id="sf_anchor_1320",
                opening_id="op_0002",
                start_fen=chess.STARTING_FEN,
                current_fen="rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
                last_move_uci="e2e4",
                last_move_san="e4",
                ply_count=1,
            )
        )

    provider = DashboardDataProvider(
        db_path,
        models_config=tmp_path / "missing_models.yaml",
        local_config=tmp_path / "missing_local.yaml",
        probes_path=tmp_path / "missing_probes.jsonl",
    )
    server = create_dashboard_server(provider, host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        base = f"http://127.0.0.1:{port}"
        with httpx.Client(base_url=base, timeout=5.0, trust_env=False) as client:
            r_html = client.get("/")
            assert r_html.status_code == 200
            assert "decision-chess" in r_html.text

            r_over = client.get("/api/overview", params={"track": "ascii_san_v1"})
            assert r_over.status_code == 200
            over = r_over.json()
            assert over["summary"]["active_games"] == 1
            assert over["summary"]["tournament_games"] == 1
            assert any(row["bot_id"] == "model_alpha" for row in over["leaderboard"])

            r_active = client.get("/api/active")
            assert r_active.status_code == 200
            active_games = r_active.json()["active_games"]
            assert len(active_games) == 1
            assert active_games[0]["last_move_san"] == "e4"

            r_games = client.get("/api/games", params={"track": "ascii_san_v1", "stage": "tournament"})
            assert r_games.status_code == 200
            games = r_games.json()["games"]
            assert len(games) == 1
            assert games[0]["game_id"] == rec.game_id

            r_replay = client.get(f"/api/games/{rec.game_id}")
            assert r_replay.status_code == 200
            rep = r_replay.json()
            assert rep["live"] is False
            assert len(rep["frames"]) == rec.ply_count + 1
            assert rep["frames"][0]["ply"] == 0
            assert rep["frames"][1]["from_sq"] is not None
            assert len(rep["frames"][1]["top_probs"]) > 0

            # Live active game snapshot is also viewable on the board.
            r_live = client.get("/api/games/g_live_test")
            assert r_live.status_code == 200
            assert r_live.json()["live"] is True
    finally:
        server.shutdown()
        server.server_close()
