"""Unified SQLite logging store for benchmark games, plies, and Step 1 probes."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Self

SCHEMA_SQL = """
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS games (
    game_id TEXT PRIMARY KEY,
    stage TEXT NOT NULL,
    track TEXT NOT NULL DEFAULT 'local',
    white_id TEXT NOT NULL,
    black_id TEXT NOT NULL,
    opening_id TEXT NOT NULL,
    start_fen TEXT NOT NULL,
    result TEXT NOT NULL CHECK (result IN ('1-0', '0-1', '1/2-1/2')),
    termination_reason TEXT NOT NULL,
    ply_count INTEGER NOT NULL,
    pgn TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE (stage, track, opening_id, white_id, black_id)
);

CREATE INDEX IF NOT EXISTS idx_games_stage_track ON games(stage, track);
CREATE INDEX IF NOT EXISTS idx_games_players ON games(white_id, black_id);

CREATE TABLE IF NOT EXISTS plies (
    game_id TEXT NOT NULL REFERENCES games(game_id) ON DELETE CASCADE,
    ply_index INTEGER NOT NULL,
    side TEXT NOT NULL CHECK (side IN ('white', 'black')),
    bot_id TEXT NOT NULL,
    fen_before TEXT NOT NULL,
    chosen_uci TEXT NOT NULL,
    latency_ms REAL NOT NULL,
    cost_usd REAL NOT NULL DEFAULT 0.0,
    probs_json TEXT,
    PRIMARY KEY (game_id, ply_index)
);

CREATE TABLE IF NOT EXISTS step1_probes (
    probe_id TEXT PRIMARY KEY,
    track TEXT NOT NULL,
    bot_id TEXT NOT NULL,
    position_id TEXT NOT NULL,
    shuffle_seed INTEGER NOT NULL,
    chosen_uci TEXT NOT NULL,
    win_pct_drop REAL,
    probs_json TEXT,
    latency_ms REAL NOT NULL,
    cost_usd REAL NOT NULL DEFAULT 0.0,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_probes_bot_pos ON step1_probes(bot_id, position_id);

CREATE TABLE IF NOT EXISTS active_games (
    game_id TEXT PRIMARY KEY,
    stage TEXT NOT NULL,
    track TEXT NOT NULL,
    white_id TEXT NOT NULL,
    black_id TEXT NOT NULL,
    opening_id TEXT NOT NULL,
    start_fen TEXT NOT NULL,
    current_fen TEXT NOT NULL,
    last_move_uci TEXT,
    last_move_san TEXT,
    ply_count INTEGER NOT NULL DEFAULT 0,
    started_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS position_evals (
    fen TEXT NOT NULL,
    depth INTEGER NOT NULL,
    best_uci TEXT NOT NULL,
    best_win_pct REAL NOT NULL,
    move_win_pcts_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (fen, depth)
);
"""


@dataclass(frozen=True, slots=True)
class GameRecord:
    """Single completed chess game row."""

    game_id: str
    stage: str
    track: str
    white_id: str
    black_id: str
    opening_id: str
    start_fen: str
    result: str
    termination_reason: str
    ply_count: int
    pgn: str
    created_at: str = ""


@dataclass(frozen=True, slots=True)
class PlyRecord:
    """Per-ply telemetry row (optional child rows of ``games``)."""

    game_id: str
    ply_index: int
    side: str
    bot_id: str
    fen_before: str
    chosen_uci: str
    latency_ms: float
    cost_usd: float = 0.0
    probs: dict[str, float] | None = None


@dataclass(frozen=True, slots=True)
class ProbeRecord:
    """Single-move Step 1 probe result row."""

    probe_id: str
    track: str
    bot_id: str
    position_id: str
    shuffle_seed: int
    chosen_uci: str
    win_pct_drop: float | None
    latency_ms: float
    cost_usd: float = 0.0
    probs: dict[str, float] | None = None
    created_at: str = ""


@dataclass(frozen=True, slots=True)
class PositionEvalRecord:
    """Cached Stockfish MultiPV=all evaluation for one board FEN at a fixed depth."""

    fen: str
    depth: int
    best_uci: str
    best_win_pct: float
    move_win_pcts: dict[str, float]
    created_at: str = ""


@dataclass(frozen=True, slots=True)
class ActiveGameRecord:
    """Live snapshot of a game currently being played."""

    game_id: str
    stage: str
    track: str
    white_id: str
    black_id: str
    opening_id: str
    start_fen: str
    current_fen: str
    last_move_uci: str | None = None
    last_move_san: str | None = None
    ply_count: int = 0
    started_at: str = ""
    updated_at: str = ""


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class BenchmarkStore:
    """SQLite persistence layer with crash-resumable game deduplication."""

    def __init__(self, db_path: str | Path, *, check_same_thread: bool = True) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(
            self.db_path, timeout=10.0, check_same_thread=check_same_thread
        )
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(SCHEMA_SQL)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def close(self) -> None:
        self._conn.close()

    def existing_game_keys(
        self, stage: str, track: str = "local"
    ) -> set[tuple[str, str, str]]:
        """Return set of (opening_id, white_id, black_id) already stored for one stage."""
        rows = self._conn.execute(
            """
            SELECT opening_id, white_id, black_id
            FROM games
            WHERE stage = ? AND track = ?
            """,
            (stage, track),
        ).fetchall()
        return {(r["opening_id"], r["white_id"], r["black_id"]) for r in rows}

    def existing_track_game_keys(self, track: str) -> set[tuple[str, str, str]]:
        """Return set of (opening_id, white_id, black_id) stored across ALL stages for ``track``."""
        rows = self._conn.execute(
            """
            SELECT opening_id, white_id, black_id
            FROM games
            WHERE track = ?
            """,
            (track,),
        ).fetchall()
        return {(r["opening_id"], r["white_id"], r["black_id"]) for r in rows}

    def ply_telemetry_by_bot(self, track: str | None = None) -> dict[str, dict[str, float]]:
        """Return per-bot ply count, mean latency_ms, and total cost_usd from ``plies``."""
        if track is None:
            rows = self._conn.execute(
                """
                SELECT bot_id, COUNT(*) AS plies, AVG(latency_ms) AS avg_ms,
                       SUM(cost_usd) AS total_cost
                FROM plies
                GROUP BY bot_id
                """
            ).fetchall()
        else:
            rows = self._conn.execute(
                """
                SELECT p.bot_id, COUNT(*) AS plies, AVG(p.latency_ms) AS avg_ms,
                       SUM(p.cost_usd) AS total_cost
                FROM plies p
                JOIN games g ON g.game_id = p.game_id
                WHERE g.track = ?
                GROUP BY p.bot_id
                """,
                (track,),
            ).fetchall()
        return {
            r["bot_id"]: {
                "plies": float(r["plies"]),
                "avg_latency_ms": float(r["avg_ms"] or 0.0),
                "total_cost_usd": float(r["total_cost"] or 0.0),
            }
            for r in rows
        }

    def save_game(
        self,
        game: GameRecord,
        plies: Iterable[PlyRecord] | None = None,
    ) -> None:
        created_at = game.created_at or utc_now_iso()
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO games (
                    game_id, stage, track, white_id, black_id,
                    opening_id, start_fen, result, termination_reason,
                    ply_count, pgn, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    game.game_id,
                    game.stage,
                    game.track,
                    game.white_id,
                    game.black_id,
                    game.opening_id,
                    game.start_fen,
                    game.result,
                    game.termination_reason,
                    game.ply_count,
                    game.pgn,
                    created_at,
                ),
            )
            if plies:
                self._conn.executemany(
                    """
                    INSERT INTO plies (
                        game_id, ply_index, side, bot_id, fen_before,
                        chosen_uci, latency_ms, cost_usd, probs_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            p.game_id,
                            p.ply_index,
                            p.side,
                            p.bot_id,
                            p.fen_before,
                            p.chosen_uci,
                            p.latency_ms,
                            p.cost_usd,
                            json.dumps(p.probs) if p.probs is not None else None,
                        )
                        for p in plies
                    ],
                )

    def fetch_games(
        self,
        stages: Iterable[str] | None = None,
        track: str | None = None,
    ) -> list[GameRecord]:
        clauses: list[str] = []
        params: list[object] = []
        if stages is not None:
            stage_list = list(stages)
            if not stage_list:
                return []
            placeholders = ",".join("?" for _ in stage_list)
            clauses.append(f"stage IN ({placeholders})")
            params.extend(stage_list)
        if track is not None:
            clauses.append("track = ?")
            params.append(track)

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self._conn.execute(
            f"""
            SELECT game_id, stage, track, white_id, black_id, opening_id,
                   start_fen, result, termination_reason, ply_count, pgn, created_at
            FROM games
            {where}
            ORDER BY created_at ASC, game_id ASC
            """,
            params,
        ).fetchall()
        return [
            GameRecord(
                game_id=r["game_id"],
                stage=r["stage"],
                track=r["track"],
                white_id=r["white_id"],
                black_id=r["black_id"],
                opening_id=r["opening_id"],
                start_fen=r["start_fen"],
                result=r["result"],
                termination_reason=r["termination_reason"],
                ply_count=r["ply_count"],
                pgn=r["pgn"],
                created_at=r["created_at"],
            )
            for r in rows
        ]

    def fetch_game_by_id(self, game_id: str) -> GameRecord | None:
        row = self._conn.execute(
            """
            SELECT game_id, stage, track, white_id, black_id, opening_id,
                   start_fen, result, termination_reason, ply_count, pgn, created_at
            FROM games
            WHERE game_id = ?
            """,
            (game_id,),
        ).fetchone()
        if row is None:
            return None
        return GameRecord(
            game_id=row["game_id"],
            stage=row["stage"],
            track=row["track"],
            white_id=row["white_id"],
            black_id=row["black_id"],
            opening_id=row["opening_id"],
            start_fen=row["start_fen"],
            result=row["result"],
            termination_reason=row["termination_reason"],
            ply_count=row["ply_count"],
            pgn=row["pgn"],
            created_at=row["created_at"],
        )

    def fetch_plies(self, game_id: str) -> list[PlyRecord]:
        rows = self._conn.execute(
            """
            SELECT game_id, ply_index, side, bot_id, fen_before,
                   chosen_uci, latency_ms, cost_usd, probs_json
            FROM plies
            WHERE game_id = ?
            ORDER BY ply_index ASC
            """,
            (game_id,),
        ).fetchall()
        return [
            PlyRecord(
                game_id=r["game_id"],
                ply_index=int(r["ply_index"]),
                side=r["side"],
                bot_id=r["bot_id"],
                fen_before=r["fen_before"],
                chosen_uci=r["chosen_uci"],
                latency_ms=float(r["latency_ms"]),
                cost_usd=float(r["cost_usd"]),
                probs=json.loads(r["probs_json"]) if r["probs_json"] else None,
            )
            for r in rows
        ]

    def upsert_active_game(self, active: ActiveGameRecord) -> None:
        now = active.updated_at or utc_now_iso()
        started = active.started_at or now
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO active_games (
                    game_id, stage, track, white_id, black_id, opening_id,
                    start_fen, current_fen, last_move_uci, last_move_san,
                    ply_count, started_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(game_id) DO UPDATE SET
                    current_fen = excluded.current_fen,
                    last_move_uci = excluded.last_move_uci,
                    last_move_san = excluded.last_move_san,
                    ply_count = excluded.ply_count,
                    updated_at = excluded.updated_at
                """,
                (
                    active.game_id,
                    active.stage,
                    active.track,
                    active.white_id,
                    active.black_id,
                    active.opening_id,
                    active.start_fen,
                    active.current_fen,
                    active.last_move_uci,
                    active.last_move_san,
                    active.ply_count,
                    started,
                    now,
                ),
            )

    def delete_active_game(self, game_id: str) -> None:
        with self._conn:
            self._conn.execute("DELETE FROM active_games WHERE game_id = ?", (game_id,))

    def fetch_active_games(self, track: str | None = None) -> list[ActiveGameRecord]:
        if track is None:
            rows = self._conn.execute(
                """
                SELECT game_id, stage, track, white_id, black_id, opening_id,
                       start_fen, current_fen, last_move_uci, last_move_san,
                       ply_count, started_at, updated_at
                FROM active_games
                ORDER BY updated_at DESC, started_at DESC
                """
            ).fetchall()
        else:
            rows = self._conn.execute(
                """
                SELECT game_id, stage, track, white_id, black_id, opening_id,
                       start_fen, current_fen, last_move_uci, last_move_san,
                       ply_count, started_at, updated_at
                FROM active_games
                WHERE track = ?
                ORDER BY updated_at DESC, started_at DESC
                """,
                (track,),
            ).fetchall()
        return [
            ActiveGameRecord(
                game_id=r["game_id"],
                stage=r["stage"],
                track=r["track"],
                white_id=r["white_id"],
                black_id=r["black_id"],
                opening_id=r["opening_id"],
                start_fen=r["start_fen"],
                current_fen=r["current_fen"],
                last_move_uci=r["last_move_uci"],
                last_move_san=r["last_move_san"],
                ply_count=int(r["ply_count"]),
                started_at=r["started_at"],
                updated_at=r["updated_at"],
            )
            for r in rows
        ]

    def existing_probe_keys(self, track: str) -> set[tuple[str, str, int]]:
        """Return set of (bot_id, position_id, shuffle_seed) already stored for ``track``."""
        rows = self._conn.execute(
            """
            SELECT bot_id, position_id, shuffle_seed
            FROM step1_probes
            WHERE track = ?
            """,
            (track,),
        ).fetchall()
        return {(r["bot_id"], r["position_id"], int(r["shuffle_seed"])) for r in rows}

    def save_probe(self, probe: ProbeRecord) -> None:
        created_at = probe.created_at or utc_now_iso()
        with self._conn:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO step1_probes (
                    probe_id, track, bot_id, position_id, shuffle_seed,
                    chosen_uci, win_pct_drop, probs_json, latency_ms,
                    cost_usd, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    probe.probe_id,
                    probe.track,
                    probe.bot_id,
                    probe.position_id,
                    probe.shuffle_seed,
                    probe.chosen_uci,
                    probe.win_pct_drop,
                    json.dumps(probe.probs) if probe.probs is not None else None,
                    probe.latency_ms,
                    probe.cost_usd,
                    created_at,
                ),
            )

    def fetch_probes(
        self,
        *,
        track: str | None = None,
        bot_ids: Iterable[str] | None = None,
    ) -> list[ProbeRecord]:
        clauses: list[str] = []
        params: list[object] = []
        if track is not None:
            clauses.append("track = ?")
            params.append(track)
        if bot_ids is not None:
            bids = list(bot_ids)
            if not bids:
                return []
            placeholders = ",".join("?" for _ in bids)
            clauses.append(f"bot_id IN ({placeholders})")
            params.extend(bids)

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self._conn.execute(
            f"""
            SELECT probe_id, track, bot_id, position_id, shuffle_seed,
                   chosen_uci, win_pct_drop, probs_json, latency_ms,
                   cost_usd, created_at
            FROM step1_probes
            {where}
            ORDER BY bot_id ASC, position_id ASC, shuffle_seed ASC
            """,
            params,
        ).fetchall()
        return [
            ProbeRecord(
                probe_id=r["probe_id"],
                track=r["track"],
                bot_id=r["bot_id"],
                position_id=r["position_id"],
                shuffle_seed=int(r["shuffle_seed"]),
                chosen_uci=r["chosen_uci"],
                win_pct_drop=float(r["win_pct_drop"]) if r["win_pct_drop"] is not None else None,
                latency_ms=float(r["latency_ms"]),
                cost_usd=float(r["cost_usd"]),
                probs=json.loads(r["probs_json"]) if r["probs_json"] else None,
                created_at=r["created_at"],
            )
            for r in rows
        ]

    def fetch_model_plies(
        self,
        *,
        track: str,
        bot_ids: Iterable[str] | None = None,
        exclude_local_anchors: bool = True,
    ) -> list[PlyRecord]:
        """Fetch per-ply rows (with probs_json) for tournament games on ``track``."""
        clauses = ["g.track = ?", "p.probs_json IS NOT NULL"]
        params: list[object] = [track]
        if exclude_local_anchors:
            clauses.append("p.bot_id NOT LIKE 'sf_%'")
            clauses.append("p.bot_id != 'uniform_random'")
        if bot_ids is not None:
            bids = list(bot_ids)
            if not bids:
                return []
            placeholders = ",".join("?" for _ in bids)
            clauses.append(f"p.bot_id IN ({placeholders})")
            params.extend(bids)

        rows = self._conn.execute(
            f"""
            SELECT p.game_id, p.ply_index, p.side, p.bot_id, p.fen_before,
                   p.chosen_uci, p.latency_ms, p.cost_usd, p.probs_json
            FROM plies p
            JOIN games g ON g.game_id = p.game_id
            WHERE {' AND '.join(clauses)}
            ORDER BY p.bot_id ASC, p.game_id ASC, p.ply_index ASC
            """,
            params,
        ).fetchall()
        return [
            PlyRecord(
                game_id=r["game_id"],
                ply_index=int(r["ply_index"]),
                side=r["side"],
                bot_id=r["bot_id"],
                fen_before=r["fen_before"],
                chosen_uci=r["chosen_uci"],
                latency_ms=float(r["latency_ms"]),
                cost_usd=float(r["cost_usd"]),
                probs=json.loads(r["probs_json"]) if r["probs_json"] else None,
            )
            for r in rows
        ]

    def save_position_evals(self, evals: Iterable[PositionEvalRecord]) -> None:
        now = utc_now_iso()
        with self._conn:
            self._conn.executemany(
                """
                INSERT OR REPLACE INTO position_evals (
                    fen, depth, best_uci, best_win_pct, move_win_pcts_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        ev.fen,
                        ev.depth,
                        ev.best_uci,
                        ev.best_win_pct,
                        json.dumps(ev.move_win_pcts),
                        ev.created_at or now,
                    )
                    for ev in evals
                ],
            )

    def fetch_position_evals(
        self,
        *,
        depth: int,
        fens: Iterable[str] | None = None,
    ) -> dict[str, PositionEvalRecord]:
        if fens is not None:
            fen_list = list(set(fens))
            if not fen_list:
                return {}
            out: dict[str, PositionEvalRecord] = {}
            # Chunk IN-clauses to stay safely under SQLite's parameter limit.
            for i in range(0, len(fen_list), 500):
                chunk = fen_list[i : i + 500]
                placeholders = ",".join("?" for _ in chunk)
                rows = self._conn.execute(
                    f"""
                    SELECT fen, depth, best_uci, best_win_pct, move_win_pcts_json, created_at
                    FROM position_evals
                    WHERE depth = ? AND fen IN ({placeholders})
                    """,
                    [depth, *chunk],
                ).fetchall()
                for r in rows:
                    out[r["fen"]] = PositionEvalRecord(
                        fen=r["fen"],
                        depth=int(r["depth"]),
                        best_uci=r["best_uci"],
                        best_win_pct=float(r["best_win_pct"]),
                        move_win_pcts={
                            k: float(v) for k, v in json.loads(r["move_win_pcts_json"]).items()
                        },
                        created_at=r["created_at"],
                    )
            return out

        rows = self._conn.execute(
            """
            SELECT fen, depth, best_uci, best_win_pct, move_win_pcts_json, created_at
            FROM position_evals
            WHERE depth = ?
            """,
            (depth,),
        ).fetchall()
        return {
            r["fen"]: PositionEvalRecord(
                fen=r["fen"],
                depth=int(r["depth"]),
                best_uci=r["best_uci"],
                best_win_pct=float(r["best_win_pct"]),
                move_win_pcts={
                    k: float(v) for k, v in json.loads(r["move_win_pcts_json"]).items()
                },
                created_at=r["created_at"],
            )
            for r in rows
        }
