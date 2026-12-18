"""Local live HTTP dashboard server & JSON API for decision-chess."""

from __future__ import annotations

import io
import json
import threading
from datetime import UTC, datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import chess
import chess.pgn

from decision_chess.bots.local import load_bot_specs
from decision_chess.bots.openrouter import load_model_specs
from decision_chess.probes import ProbePosition, load_probes, summarize_probes
from decision_chess.rating import SolveResult, solve_elo
from decision_chess.representations import PRIMARY_TRACK
from decision_chess.storage import BenchmarkStore

STATIC_DIR = Path(__file__).resolve().parent / "static"


def _parse_iso_age_s(ts: str) -> float:
    if not ts:
        return 0.0
    try:
        dt = datetime.fromisoformat(ts)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        return max(0.0, (datetime.now(UTC) - dt).total_seconds())
    except ValueError:
        return 0.0


class DashboardDataProvider:
    """Thread-safe read-only query & caching layer backed by SQLite."""

    def __init__(
        self,
        db_path: str | Path,
        *,
        models_config: str | Path = "configs/models.yaml",
        local_config: str | Path = "configs/step0_bots.yaml",
        probes_path: str | Path = "data/step1_probes.jsonl",
    ) -> None:
        self.db_path = Path(db_path)
        self.models_config = Path(models_config)
        self.local_config = Path(local_config)
        self.probes_path = Path(probes_path)

        self._anchor_id = "sf_anchor_1320"
        self._anchor_elo = 1320.0
        self._local_ids: set[str] = set()
        if self.local_config.is_file():
            specs, anchor_id = load_bot_specs(self.local_config)
            self._anchor_id = anchor_id
            anchor_spec = next(s for s in specs if s.bot_id == anchor_id)
            self._anchor_elo = (
                anchor_spec.anchor_elo if anchor_spec.anchor_elo is not None else 1320.0
            )
            self._local_ids = {s.bot_id for s in specs}

        self._model_meta: dict[str, dict[str, Any]] = {}
        if self.models_config.is_file():
            for m in load_model_specs(self.models_config):
                self._model_meta[m.bot_id] = {
                    "slug": m.slug,
                    "tier": m.tier,
                    "free": m.free,
                    "input_price_per_m": m.input_price_per_m,
                }

        self._probes: list[ProbePosition] = (
            load_probes(self.probes_path) if self.probes_path.is_file() else []
        )

        self._cache_lock = threading.Lock()
        self._solve_cache: dict[tuple[Any, ...], SolveResult] = {}

    def _open_store(self) -> BenchmarkStore:
        return BenchmarkStore(self.db_path)

    def _cached_solve(
        self,
        store: BenchmarkStore,
        *,
        track: str,
        freeze_step0: bool,
    ) -> tuple[SolveResult | None, int, int]:
        step0_games = store.fetch_games(stages=["step0_anchor"], track="local")
        tourn_games = store.fetch_games(
            stages=["step2_initial", "step3_refine"], track=track
        )
        all_games = [*step0_games, *tourn_games]
        if not all_games:
            return None, 0, 0

        last_ts = all_games[-1].created_at if all_games else ""
        cache_key = (track, freeze_step0, len(step0_games), len(tourn_games), last_ts)
        with self._cache_lock:
            cached = self._solve_cache.get(cache_key)
        if cached is not None:
            return cached, len(step0_games), len(tourn_games)

        if freeze_step0 and step0_games and tourn_games:
            s0 = solve_elo(
                step0_games,
                fixed_ratings={self._anchor_id: self._anchor_elo},
                n_bootstrap=0,
            )
            fixed = {r.bot_id: r.elo for r in s0.ratings}
            solved = solve_elo(tourn_games, fixed_ratings=fixed, n_bootstrap=200, seed=42)
        else:
            solved = solve_elo(
                all_games,
                fixed_ratings={self._anchor_id: self._anchor_elo},
                n_bootstrap=200,
                seed=42,
            )

        with self._cache_lock:
            self._solve_cache.clear()
            self._solve_cache[cache_key] = solved
        return solved, len(step0_games), len(tourn_games)

    def get_overview(
        self,
        *,
        track: str = PRIMARY_TRACK,
        freeze_step0: bool = False,
    ) -> dict[str, Any]:
        with self._open_store() as store:
            solved, step0_n, tourn_n = self._cached_solve(
                store, track=track, freeze_step0=freeze_step0
            )
            active = store.fetch_active_games()
            telemetry = store.ply_telemetry_by_bot(track=track)
            probe_records = store.fetch_probes()

        # Map Step 1 probes: track-specific for decision models, any track for format-agnostic local anchors.
        probe_by_bot: dict[str, dict[str, Any]] = {}
        if self._probes and probe_records:
            for s in summarize_probes(probe_records, self._probes):
                is_local = s.bot_id in self._local_ids
                if (not is_local and s.track == track) or (
                    is_local and s.bot_id not in probe_by_bot
                ):
                    probe_by_bot[s.bot_id] = {
                        "trials": s.trials,
                        "mean_win_pct_drop": round(s.mean_win_pct_drop, 2),
                        "median_win_pct_drop": round(s.median_win_pct_drop, 2),
                        "top1_pct": round(s.top1_pct, 1),
                        "top3_pct": round(s.top3_pct, 1),
                        "order_flip_rate": (
                            None if s.order_flip_rate is None else round(s.order_flip_rate, 1)
                        ),
                        "probe_latency_ms": round(s.mean_latency_ms, 0),
                        "probe_cost_usd": round(s.total_cost_usd, 5),
                    }

        rating_map = {r.bot_id: r for r in solved.ratings} if solved else {}
        all_bot_ids = set(rating_map.keys()) | set(probe_by_bot.keys()) | set(telemetry.keys())

        rows: list[dict[str, Any]] = []
        total_game_cost = 0.0
        total_probe_cost = 0.0

        for bot_id in all_bot_ids:
            r = rating_map.get(bot_id)
            p = probe_by_bot.get(bot_id)
            t = telemetry.get(bot_id)
            meta = self._model_meta.get(bot_id, {})
            is_local = bot_id in self._local_ids

            game_cost = float(t["total_cost_usd"]) if t else 0.0
            probe_cost = float(p["probe_cost_usd"]) if p else 0.0
            total_game_cost += game_cost
            total_probe_cost += probe_cost

            avg_ms = (
                round(t["avg_latency_ms"], 0)
                if t and t["avg_latency_ms"] > 0
                else (p["probe_latency_ms"] if p else None)
            )

            rows.append(
                {
                    "bot_id": bot_id,
                    "kind": "anchor" if is_local else "model",
                    "tier": "anchor" if is_local else meta.get("tier", "model"),
                    "slug": meta.get("slug"),
                    "free": meta.get("free", is_local),
                    "elo": round(r.elo, 1) if r else None,
                    "ci_low": round(r.ci_low, 0) if r else None,
                    "ci_high": round(r.ci_high, 0) if r else None,
                    "se": round(r.se, 1) if r else None,
                    "is_fixed": bool(r.is_fixed) if r else False,
                    "games": r.games if r else 0,
                    "wins": r.wins if r else 0,
                    "draws": r.draws if r else 0,
                    "losses": r.losses if r else 0,
                    "score_pct": round(r.score_pct, 1) if r else None,
                    "draw_pct": round(r.draw_pct, 1) if r else None,
                    "win_pct_drop": p["mean_win_pct_drop"] if p else None,
                    "median_win_drop": p["median_win_pct_drop"] if p else None,
                    "top1_pct": p["top1_pct"] if p else None,
                    "top3_pct": p["top3_pct"] if p else None,
                    "order_flip_rate": None if is_local else (p["order_flip_rate"] if p else None),
                    "avg_latency_ms": avg_ms,
                    "game_cost_usd": round(game_cost, 5),
                    "probe_cost_usd": round(probe_cost, 5),
                    "total_cost_usd": round(game_cost + probe_cost, 5),
                }
            )

        # Default sort: solved Elo desc (models without full games sorted by Win% drop asc below).
        rows.sort(
            key=lambda row: (
                0 if row["elo"] is not None else 1,
                -(row["elo"] if row["elo"] is not None else -9999.0),
                row["win_pct_drop"] if row["win_pct_drop"] is not None else 999.0,
            )
        )

        return {
            "track": track,
            "freeze_step0": freeze_step0,
            "updated_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "summary": {
                "step0_games": step0_n,
                "tournament_games": tourn_n,
                "total_games": step0_n + tourn_n,
                "active_games": len(active),
                "models_tracked": sum(1 for row in rows if row["kind"] == "model"),
                "anchors_tracked": sum(1 for row in rows if row["kind"] == "anchor"),
                "white_advantage_elo": (
                    round(solved.white_advantage_elo, 1) if solved else 0.0
                ),
                "total_game_cost_usd": round(total_game_cost, 5),
                "total_probe_cost_usd": round(total_probe_cost, 5),
                "total_cost_usd": round(total_game_cost + total_probe_cost, 5),
            },
            "leaderboard": rows,
            "warnings": solved.warnings if solved else [],
        }

    def get_active_games(self, *, track: str | None = None) -> list[dict[str, Any]]:
        with self._open_store() as store:
            active = store.fetch_active_games(track=track)
        return [
            {
                "game_id": g.game_id,
                "stage": g.stage,
                "track": g.track,
                "white_id": g.white_id,
                "black_id": g.black_id,
                "opening_id": g.opening_id,
                "start_fen": g.start_fen,
                "current_fen": g.current_fen,
                "last_move_uci": g.last_move_uci,
                "last_move_san": g.last_move_san,
                "ply_count": g.ply_count,
                "started_at": g.started_at,
                "updated_at": g.updated_at,
                "elapsed_s": round(_parse_iso_age_s(g.started_at), 1),
                "idle_s": round(_parse_iso_age_s(g.updated_at), 1),
            }
            for g in active
        ]

    def get_finished_games(
        self,
        *,
        track: str | None = PRIMARY_TRACK,
        stage: str = "tournament",
        bot: str | None = None,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        stages_filter: list[str] | None
        track_filter: str | None = track
        if stage == "tournament":
            stages_filter = ["step2_initial", "step3_refine"]
        elif stage == "step0":
            stages_filter = ["step0_anchor"]
            track_filter = "local"
        elif stage == "all":
            stages_filter = None
            track_filter = None
        else:
            stages_filter = [stage]

        with self._open_store() as store:
            games = store.fetch_games(stages=stages_filter, track=track_filter)

        if bot:
            q = bot.lower()
            games = [
                g for g in games if q in g.white_id.lower() or q in g.black_id.lower()
            ]

        # Return newest first.
        games.reverse()
        return [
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
            }
            for g in games[: max(1, min(limit, 500))]
        ]

    def get_game_replay(self, game_id: str) -> dict[str, Any] | None:
        with self._open_store() as store:
            game = store.fetch_game_by_id(game_id)
            plies = store.fetch_plies(game_id) if game is not None else []
            active_list = [] if game is not None else store.fetch_active_games()

        if game is None:
            active = next((a for a in active_list if a.game_id == game_id), None)
            if active is None:
                return None
            from_sq = active.last_move_uci[:2] if active.last_move_uci else None
            to_sq = active.last_move_uci[2:4] if active.last_move_uci else None
            return {
                "live": True,
                "game_id": active.game_id,
                "stage": active.stage,
                "track": active.track,
                "white_id": active.white_id,
                "black_id": active.black_id,
                "opening_id": active.opening_id,
                "result": "*",
                "termination_reason": "in_progress",
                "ply_count": active.ply_count,
                "frames": [
                    {
                        "ply": active.ply_count,
                        "fen": active.current_fen,
                        "uci": active.last_move_uci,
                        "san": active.last_move_san,
                        "from_sq": from_sq,
                        "to_sq": to_sq,
                        "side": "white" if active.ply_count % 2 == 1 else "black",
                        "bot_id": None,
                        "latency_ms": None,
                        "cost_usd": None,
                        "top_probs": [],
                    }
                ],
            }

        ply_map = {p.ply_index: p for p in plies}
        board = chess.Board(game.start_fen)
        frames: list[dict[str, Any]] = [
            {
                "ply": 0,
                "fen": board.fen(),
                "uci": None,
                "san": None,
                "from_sq": None,
                "to_sq": None,
                "side": None,
                "bot_id": None,
                "latency_ms": None,
                "cost_usd": None,
                "top_probs": [],
            }
        ]

        parsed = chess.pgn.read_game(io.StringIO(game.pgn))
        moves = list(parsed.mainline_moves()) if parsed is not None else []

        for idx, mv in enumerate(moves):
            side = "white" if board.turn == chess.WHITE else "black"
            bot_id = game.white_id if side == "white" else game.black_id
            san = board.san(mv)
            uci = mv.uci()

            p_rec = ply_map.get(idx)
            top_probs: list[dict[str, Any]] = []
            if p_rec and p_rec.probs:
                ranked = sorted(
                    p_rec.probs.items(), key=lambda kv: kv[1], reverse=True
                )[:6]
                for cand_uci, prob in ranked:
                    try:
                        cand_mv = chess.Move.from_uci(cand_uci)
                        cand_san = board.san(cand_mv) if cand_mv in board.legal_moves else cand_uci
                    except ValueError:
                        cand_san = cand_uci
                    top_probs.append(
                        {"uci": cand_uci, "san": cand_san, "prob": round(float(prob), 4)}
                    )

            board.push(mv)
            frames.append(
                {
                    "ply": idx + 1,
                    "fen": board.fen(),
                    "uci": uci,
                    "san": san,
                    "from_sq": uci[:2],
                    "to_sq": uci[2:4],
                    "side": side,
                    "bot_id": p_rec.bot_id if p_rec else bot_id,
                    "latency_ms": round(p_rec.latency_ms, 1) if p_rec else None,
                    "cost_usd": round(p_rec.cost_usd, 6) if p_rec else None,
                    "top_probs": top_probs,
                }
            )

        return {
            "live": False,
            "game_id": game.game_id,
            "stage": game.stage,
            "track": game.track,
            "white_id": game.white_id,
            "black_id": game.black_id,
            "opening_id": game.opening_id,
            "result": game.result,
            "termination_reason": game.termination_reason,
            "ply_count": game.ply_count,
            "created_at": game.created_at,
            "pgn": game.pgn,
            "frames": frames,
        }


class _ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True


def create_dashboard_server(
    provider: DashboardDataProvider,
    *,
    host: str = "127.0.0.1",
    port: int = 5678,
) -> ThreadingHTTPServer:
    """Create a local multi-threaded HTTP server serving the live dashboard."""
    html_path = STATIC_DIR / "dashboard.html"

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            # Keep terminal output quiet during live polling.
            return

        def _send_json(self, payload: Any, status: HTTPStatus = HTTPStatus.OK) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_html(self, html_bytes: bytes) -> None:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(html_bytes)))
            self.end_headers()
            self.wfile.write(html_bytes)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            qs = parse_qs(parsed.query)

            if path in ("/", "/index.html"):
                if not html_path.is_file():
                    self._send_json(
                        {"error": "dashboard.html not found"}, HTTPStatus.NOT_FOUND
                    )
                    return
                self._send_html(html_path.read_bytes())
                return

            if path == "/api/overview":
                track = qs.get("track", [PRIMARY_TRACK])[0]
                freeze = qs.get("freeze_step0", ["0"])[0] in ("1", "true", "yes")
                self._send_json(provider.get_overview(track=track, freeze_step0=freeze))
                return

            if path == "/api/active":
                track = qs.get("track", [None])[0]
                self._send_json({"active_games": provider.get_active_games(track=track)})
                return

            if path == "/api/games":
                track = qs.get("track", [PRIMARY_TRACK])[0]
                stage = qs.get("stage", ["tournament"])[0]
                bot = qs.get("bot", [None])[0]
                limit = int(qs.get("limit", ["150"])[0])
                self._send_json(
                    {
                        "games": provider.get_finished_games(
                            track=track, stage=stage, bot=bot, limit=limit
                        )
                    }
                )
                return

            if path.startswith("/api/games/"):
                game_id = path.removeprefix("/api/games/").strip("/")
                replay = provider.get_game_replay(game_id)
                if replay is None:
                    self._send_json({"error": "Game not found"}, HTTPStatus.NOT_FOUND)
                    return
                self._send_json(replay)
                return

            self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)

    return _ReusableThreadingHTTPServer((host, port), Handler)
