"""Tests for static site data exporter (`dchess export-site`)."""

from __future__ import annotations

import io
import json
from pathlib import Path

import chess
import chess.pgn

from decision_chess.bots.local import UniformRandomBot
from decision_chess.export_site import export_static_site
from decision_chess.runner import MatchTask, play_game
from decision_chess.storage import BenchmarkStore


def test_export_static_site_writes_overview_index_json_and_pgn(tmp_path: Path) -> None:
    db_path = tmp_path / "site.db"
    out_dir = tmp_path / "public"

    s0_rec, _ = play_game(
        UniformRandomBot("sf_anchor_1320"),
        UniformRandomBot("uniform_random"),
        MatchTask(
            stage="step0_anchor",
            track="local",
            opening_id="op_0001",
            start_fen=chess.STARTING_FEN,
            white_id="sf_anchor_1320",
            black_id="uniform_random",
            max_plies=6,
            seed=1,
        ),
    )
    t_rec, t_plies = play_game(
        UniformRandomBot("model_x"),
        UniformRandomBot("sf_anchor_1320"),
        MatchTask(
            stage="step2_initial",
            track="ascii_san_v1",
            opening_id="op_0002",
            start_fen=chess.STARTING_FEN,
            white_id="model_x",
            black_id="sf_anchor_1320",
            max_plies=8,
            log_plies=True,
            seed=2,
        ),
    )

    with BenchmarkStore(db_path) as store:
        store.save_game(s0_rec)
        store.save_game(t_rec, t_plies)

    # Plant a stale file to verify --clean removes it.
    (out_dir / "games").mkdir(parents=True, exist_ok=True)
    stale_file = out_dir / "games" / "g_stale.pgn"
    stale_file.write_text("stale", encoding="utf-8")

    summary = export_static_site(
        db_path=db_path,
        out_dir=out_dir,
        track="ascii_san_v1",
        clean=True,
        models_config=tmp_path / "missing_models.yaml",
        local_config=tmp_path / "missing_local.yaml",
        probes_path=tmp_path / "missing_probes.jsonl",
    )

    assert not stale_file.exists()
    assert summary.games_exported == 1
    assert summary.total_bytes > 0

    overview = json.loads((out_dir / "data" / "overview.json").read_text(encoding="utf-8"))
    assert overview["summary"]["tournament_games"] == 1
    assert len(overview["pair_summaries"]) >= 1
    assert any(r["bot_id"] == "model_x" for r in overview["leaderboard"])

    index = json.loads((out_dir / "data" / "games-index.json").read_text(encoding="utf-8"))
    assert index["count"] == 1
    entry = index["games"][0]
    assert entry["game_id"] == t_rec.game_id
    assert entry["json_url"] == f"/games/{t_rec.game_id}.json"
    assert entry["pgn_url"] == f"/games/{t_rec.game_id}.pgn"

    game_json = json.loads((out_dir / "games" / f"{t_rec.game_id}.json").read_text(encoding="utf-8"))
    assert len(game_json["frames"]) == t_rec.ply_count + 1
    assert len(game_json["frames"][1]["top_probs"]) > 0
    assert "pgn" not in game_json  # Kept cleanly in sibling .pgn file

    pgn_text = (out_dir / "games" / f"{t_rec.game_id}.pgn").read_text(encoding="utf-8")
    parsed = chess.pgn.read_game(io.StringIO(pgn_text))
    assert parsed is not None
    assert len(list(parsed.mainline_moves())) == t_rec.ply_count
