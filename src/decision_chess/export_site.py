"""Static site data exporter for hosting decision-chess on Astro / Cloudflare Workers."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from decision_chess.calibration import TurnSample, evaluate_calibration
from decision_chess.dashboard import DashboardDataProvider
from decision_chess.probes import load_probes, summarize_probes
from decision_chess.representations import PRIMARY_TRACK
from decision_chess.storage import BenchmarkStore


@dataclass(frozen=True, slots=True)
class ExportSiteSummary:
    """Summary of files written by ``export_static_site``."""

    out_dir: Path
    track: str
    models_count: int
    anchors_count: int
    games_exported: int
    probe_rows_exported: int
    total_bytes: int
    calibration_rows_exported: int = 0


def _write_json(path: Path, payload: object, *, compact: bool = False) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = (
        json.dumps(payload, separators=(",", ":"))
        if compact
        else json.dumps(payload, indent=2)
    )
    data = text.encode("utf-8")
    path.write_bytes(data)
    return len(data)


def export_static_site(
    db_path: str | Path,
    out_dir: str | Path,
    *,
    track: str = PRIMARY_TRACK,
    include_step0_games: bool = False,
    freeze_step0: bool = False,
    clean: bool = False,
    models_config: str | Path = "configs/models.yaml",
    local_config: str | Path = "configs/step0_bots.yaml",
    probes_path: str | Path = "data/step1_probes.jsonl",
) -> ExportSiteSummary:
    """Dump model performance, probe metrics, and per-game JSON/PGN replay assets.

    Output layout (drop directly into Astro's ``public/`` directory):
      - ``data/overview.json``     — Elo leaderboard, CIs, Win% drop, flip%, costs, H2H pairs
      - ``data/probes.json``       — Step 1 probe summaries across all tracks
      - ``data/games-index.json``  — Lightweight searchable game catalog
      - ``games/<game_id>.json``   — Precomputed move frames + SAN + top-6 move probabilities
      - ``games/<game_id>.pgn``    — Raw PGN for direct browser parsing or Lichess export
    """
    out_path = Path(out_dir)
    data_dir = out_path / "data"
    games_dir = out_path / "games"
    data_dir.mkdir(parents=True, exist_ok=True)
    games_dir.mkdir(parents=True, exist_ok=True)

    if clean:
        for old in list(games_dir.glob("*.json")) + list(games_dir.glob("*.pgn")):
            old.unlink()

    provider = DashboardDataProvider(
        db_path=db_path,
        models_config=models_config,
        local_config=local_config,
        probes_path=probes_path,
    )

    total_bytes = 0

    # 1. Overview (leaderboard + summary + pairwise head-to-head matrix)
    overview = provider.get_overview(track=track, freeze_step0=freeze_step0)
    with BenchmarkStore(db_path) as store:
        solved, _, _ = provider._cached_solve(store, track=track, freeze_step0=freeze_step0)
        overview["pair_summaries"] = (
            [asdict(p) for p in solved.pair_summaries] if solved is not None else []
        )

        # 2. Step 1 probes across all tracks (enables Track A vs Track B comparison charts)
        probes_file = Path(probes_path)
        probe_summaries = []
        if probes_file.is_file():
            probe_positions = load_probes(probes_file)
            probe_records = store.fetch_probes()
            if probe_records:
                probe_summaries = [
                    asdict(s) for s in summarize_probes(probe_records, probe_positions)
                ]

        # 3. Tournament ply calibration against cached Stockfish MultiPV=all evaluations
        calibration_depth = 10
        model_plies = store.fetch_model_plies(track=track, exclude_local_anchors=True)
        eval_map = (
            store.fetch_position_evals(
                depth=calibration_depth,
                fens=[p.fen_before for p in model_plies],
            )
            if model_plies
            else {}
        )
        cal_samples = [
            TurnSample(
                bot_id=ply.bot_id,
                track=track,
                chosen_uci=ply.chosen_uci,
                probs=ply.probs,
                move_win_pcts=eval_map[ply.fen_before].move_win_pcts,
                ply_index=ply.ply_index,
            )
            for ply in model_plies
            if ply.probs and ply.fen_before in eval_map
        ]
        elo_lookup = {
            row["bot_id"]: row.get("elo")
            for row in overview.get("leaderboard", [])
        }
        cal_summaries = evaluate_calibration(cal_samples) if cal_samples else []
        cal_summaries.sort(
            key=lambda s: (
                elo_lookup.get(s.bot_id) is not None,
                elo_lookup.get(s.bot_id) if elo_lookup.get(s.bot_id) is not None else -1e9,
            ),
            reverse=True,
        )
        calibration_rows = [
            {
                "bot_id": s.bot_id,
                "elo": elo_lookup.get(s.bot_id),
                "turns": s.turns,
                "spearman_rho": round(s.spearman_rho, 4),
                "ndcg_at_5": round(s.ndcg_at_5, 4),
                "p_good": round(s.p_good, 2),
                "p_blunder": round(s.p_blunder, 2),
                "nll_best": round(s.nll_best, 3),
                "ece_top_best": round(s.ece_top_best, 2),
                "mean_top_conf": round(s.mean_top_conf, 2),
                "top1_acc": round(s.top1_acc, 2),
                "good_move_acc": round(s.good_move_acc, 2),
                "overconf_gap_best": round(s.overconf_gap_best, 2),
                "norm_entropy": round(s.norm_entropy, 3),
                "conf_drop_corr": (
                    round(s.conf_drop_corr, 3) if s.conf_drop_corr is not None else None
                ),
            }
            for s in cal_summaries
        ]

        # 4. Finished games index + per-game JSON & PGN files
        tourn_games = store.fetch_games(
            stages=["step2_initial", "step3_refine"], track=track
        )
        export_games = list(tourn_games)
        if include_step0_games:
            step0_games = store.fetch_games(stages=["step0_anchor"], track="local")
            export_games.extend(step0_games)

    # Sort newest first for the catalog.
    export_games.sort(key=lambda g: (g.created_at, g.game_id), reverse=True)

    total_bytes += _write_json(data_dir / "overview.json", overview, compact=False)
    total_bytes += _write_json(
        data_dir / "probes.json",
        {"probes": probe_summaries},
        compact=False,
    )
    total_bytes += _write_json(
        data_dir / "calibration.json",
        {
            "source": "plies",
            "track": track,
            "depth": calibration_depth,
            "total_turns": sum(r["turns"] for r in calibration_rows),
            "models": calibration_rows,
        },
        compact=False,
    )

    index_rows: list[dict[str, object]] = []
    for g in export_games:
        replay = provider.get_game_replay(g.game_id)
        if replay is None:
            continue

        # Store raw PGN in its own file rather than duplicating inside the JSON payload.
        pgn_text = (replay.pop("pgn", None) or g.pgn).strip() + "\n"
        pgn_bytes = pgn_text.encode("utf-8")
        (games_dir / f"{g.game_id}.pgn").write_bytes(pgn_bytes)
        total_bytes += len(pgn_bytes)

        replay["pgn_url"] = f"/games/{g.game_id}.pgn"
        total_bytes += _write_json(
            games_dir / f"{g.game_id}.json", replay, compact=True
        )

        index_rows.append(
            {
                "game_id": g.game_id,
                "stage": g.stage,
                "track": g.track,
                "white_id": g.white_id,
                "black_id": g.black_id,
                "opening_id": g.opening_id,
                "result": g.result,
                "termination_reason": g.termination_reason,
                "ply_count": g.ply_count,
                "created_at": g.created_at,
                "json_url": f"/games/{g.game_id}.json",
                "pgn_url": f"/games/{g.game_id}.pgn",
            }
        )

    total_bytes += _write_json(
        data_dir / "games-index.json",
        {
            "track": track,
            "count": len(index_rows),
            "games": index_rows,
        },
        compact=True,
    )

    return ExportSiteSummary(
        out_dir=out_path,
        track=track,
        models_count=int(overview["summary"]["models_tracked"]),
        anchors_count=int(overview["summary"]["anchors_tracked"]),
        games_exported=len(index_rows),
        probe_rows_exported=len(probe_summaries),
        total_bytes=total_bytes,
        calibration_rows_exported=len(calibration_rows),
    )
