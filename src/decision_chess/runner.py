"""Game loop with FIDE draw rules, deterministic move shuffling, and banded Step 0 runner."""

from __future__ import annotations

import hashlib
import logging
import multiprocessing as mp
import random
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import chess
import chess.pgn

from decision_chess.bots.base import BotAdapter
from decision_chess.bots.local import BotSpec, build_bot
from decision_chess.openings import Opening
from decision_chess.storage import BenchmarkStore, GameRecord, PlyRecord, utc_now_iso


@dataclass(frozen=True, slots=True)
class MatchTask:
    """Single scheduled game (one opening + fixed White/Black assignment)."""

    stage: str
    track: str
    opening_id: str
    start_fen: str
    white_id: str
    black_id: str
    max_plies: int = 200
    log_plies: bool = False
    seed: int = 0


def make_game_id(
    stage: str,
    track: str,
    opening_id: str,
    white_id: str,
    black_id: str,
) -> str:
    """Deterministic unique ID for an (stage, track, opening, white, black) tuple."""
    raw = f"{stage}|{track}|{opening_id}|{white_id}|{black_id}"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
    return f"g_{digest}"


def _derive_seed(base_seed: int, *parts: object) -> int:
    h = hashlib.blake2b(digest_size=8)
    h.update(str(base_seed).encode("utf-8"))
    for p in parts:
        h.update(b"|")
        h.update(str(p).encode("utf-8"))
    return int.from_bytes(h.digest(), "big")


def _termination_label(outcome: chess.Outcome | None, hit_ply_cap: bool) -> str:
    if hit_ply_cap and outcome is None:
        return "ply_cap"
    if outcome is None:
        return "unknown"
    mapping = {
        chess.Termination.CHECKMATE: "checkmate",
        chess.Termination.STALEMATE: "stalemate",
        chess.Termination.INSUFFICIENT_MATERIAL: "insufficient_material",
        chess.Termination.SEVENTYFIVE_MOVES: "seventyfive_move_rule",
        chess.Termination.FIVEFOLD_REPETITION: "fivefold_repetition",
        chess.Termination.FIFTY_MOVES: "fifty_move_rule",
        chess.Termination.THREEFOLD_REPETITION: "threefold_repetition",
    }
    return mapping.get(outcome.termination, outcome.termination.name.lower())


def play_game(
    white: BotAdapter,
    black: BotAdapter,
    task: MatchTask,
    *,
    on_ply: Callable[[str, chess.Board, str | None, str | None, int], None] | None = None,
) -> tuple[GameRecord, list[PlyRecord]]:
    """Play a single chess game from ``task.start_fen`` with FIDE draw rules + ply cap."""
    game_id = make_game_id(
        task.stage, task.track, task.opening_id, task.white_id, task.black_id
    )
    board = chess.Board(task.start_fen)

    pgn_game = chess.pgn.Game()
    pgn_game.headers["Event"] = f"decision-chess:{task.stage}:{task.track}"
    pgn_game.headers["Site"] = "local"
    pgn_game.headers["White"] = white.bot_id
    pgn_game.headers["Black"] = black.bot_id
    pgn_game.headers["Opening"] = task.opening_id
    pgn_game.headers["SetUp"] = "1"
    pgn_game.headers["FEN"] = task.start_fen
    node: chess.pgn.GameNode = pgn_game

    plies: list[PlyRecord] = []
    ply_index = 0
    if on_ply is not None:
        on_ply(game_id, board, None, None, 0)
    outcome = board.outcome(claim_draw=True)

    while outcome is None and ply_index < task.max_plies:
        is_white = board.turn == chess.WHITE
        player = white if is_white else black
        fen_before = board.fen()

        legal_moves = list(board.legal_moves)
        shuffle_rng = random.Random(_derive_seed(task.seed, game_id, ply_index, "shuffle"))
        shuffle_rng.shuffle(legal_moves)

        move_rng = random.Random(
            _derive_seed(task.seed, game_id, ply_index, player.bot_id, "move")
        )
        res = player.select_move(board, legal_moves, move_rng)
        if res.move not in board.legal_moves:
            raise RuntimeError(
                f"Bot {player.bot_id} played illegal move {res.move.uci()} "
                f"in game {game_id} at ply {ply_index} (FEN: {fen_before})"
            )

        move_san = board.san(res.move)
        board.push(res.move)
        node = node.add_variation(res.move)

        if task.log_plies:
            plies.append(
                PlyRecord(
                    game_id=game_id,
                    ply_index=ply_index,
                    side="white" if is_white else "black",
                    bot_id=player.bot_id,
                    fen_before=fen_before,
                    chosen_uci=res.move.uci(),
                    latency_ms=res.latency_ms,
                    cost_usd=res.cost_usd,
                    probs=res.probs,
                )
            )

        ply_index += 1
        if on_ply is not None:
            on_ply(game_id, board, res.move.uci(), move_san, ply_index)
        outcome = board.outcome(claim_draw=True)

    hit_ply_cap = outcome is None and ply_index >= task.max_plies
    result_str = "1/2-1/2" if hit_ply_cap or outcome is None else outcome.result()
    term_reason = _termination_label(outcome, hit_ply_cap)

    pgn_game.headers["Result"] = result_str
    pgn_game.headers["Termination"] = term_reason
    exporter = chess.pgn.StringExporter(headers=True, variations=False, comments=False)
    pgn_text = pgn_game.accept(exporter)

    record = GameRecord(
        game_id=game_id,
        stage=task.stage,
        track=task.track,
        white_id=white.bot_id,
        black_id=black.bot_id,
        opening_id=task.opening_id,
        start_fen=task.start_fen,
        result=result_str,
        termination_reason=term_reason,
        ply_count=ply_index,
        pgn=pgn_text,
        created_at=utc_now_iso(),
    )
    return record, plies


def plan_banded_ladder_tasks(
    bot_ids: list[str],
    openings: list[Opening],
    *,
    neighbor_radius: int = 2,
    pairs_per_matchup: int = 50,
    stage: str = "step0_anchor",
    track: str = "local",
    max_plies: int = 200,
    log_plies: bool = False,
    seed: int = 2026,
    existing_keys: set[tuple[str, str, str]] | None = None,
) -> list[MatchTask]:
    """Create color-paired match tasks along a banded ladder.

    Each bot at index ``i`` plays against bots at ``i + 1 .. i + neighbor_radius``.
    For every adjacent matchup, ``pairs_per_matchup`` distinct openings are drawn
    deterministically and played twice (color swap), skipping already-recorded games.
    """
    if len(bot_ids) < 2:
        raise ValueError("Need at least 2 bots for a ladder")
    if pairs_per_matchup > len(openings):
        raise ValueError(
            f"Requested pairs_per_matchup={pairs_per_matchup}, "
            f"but opening book only has {len(openings)} openings"
        )

    existing = existing_keys or set()
    tasks: list[MatchTask] = []

    for i in range(len(bot_ids)):
        for j in range(i + 1, min(len(bot_ids), i + neighbor_radius + 1)):
            bot_a, bot_b = bot_ids[i], bot_ids[j]
            pair_rng = random.Random(_derive_seed(seed, "openings", bot_a, bot_b))
            chosen_openings = pair_rng.sample(openings, k=pairs_per_matchup)
            for op in chosen_openings:
                for white_id, black_id in ((bot_a, bot_b), (bot_b, bot_a)):
                    key = (op.opening_id, white_id, black_id)
                    if key in existing:
                        continue
                    tasks.append(
                        MatchTask(
                            stage=stage,
                            track=track,
                            opening_id=op.opening_id,
                            start_fen=op.fen,
                            white_id=white_id,
                            black_id=black_id,
                            max_plies=max_plies,
                            log_plies=log_plies,
                            seed=seed,
                        )
                    )
    return tasks


# --- Multiprocessing worker loop (explicit try/finally closes UCI engines cleanly) ---


def _worker_loop(
    task_queue: mp.Queue,
    result_queue: mp.Queue,
    specs: list[BotSpec],
    stockfish_path: str,
) -> None:
    logger = logging.getLogger(__name__)
    spec_map = {s.bot_id: s for s in specs}
    bots: dict[str, BotAdapter] = {}
    try:
        while True:
            task = task_queue.get()
            if task is None:
                break
            try:
                for bid in (task.white_id, task.black_id):
                    if bid not in bots:
                        b = build_bot(spec_map[bid], stockfish_path)
                        b.open()
                        bots[bid] = b
                rec, plies = play_game(bots[task.white_id], bots[task.black_id], task)
                result_queue.put(("ok", rec, plies))
            except Exception as exc:  # noqa: BLE001 — forward worker errors cleanly to parent
                result_queue.put(("err", repr(exc), None))
    finally:
        for bot in bots.values():
            try:
                bot.close()
            except OSError:
                logger.debug("Error closing worker bot %s", bot.bot_id, exc_info=True)


def run_match_tasks(
    tasks: list[MatchTask],
    specs: list[BotSpec],
    stockfish_path: str | Path,
    store: BenchmarkStore,
    *,
    workers: int = 1,
    on_game_complete: Callable[[GameRecord], None] | None = None,
) -> list[GameRecord]:
    """Execute match tasks (single-process or multi-process) and persist each game to SQLite."""
    if not tasks:
        return []

    completed: list[GameRecord] = []
    if workers <= 1:
        bots: dict[str, BotAdapter] = {}
        spec_map = {s.bot_id: s for s in specs}
        try:
            for task in tasks:
                for bid in (task.white_id, task.black_id):
                    if bid not in bots:
                        b = build_bot(spec_map[bid], stockfish_path)
                        b.open()
                        bots[bid] = b
                rec, plies = play_game(bots[task.white_id], bots[task.black_id], task)
                store.save_game(rec, plies if task.log_plies else None)
                completed.append(rec)
                if on_game_complete:
                    on_game_complete(rec)
        finally:
            for b in bots.values():
                b.close()
        return completed

    ctx = mp.get_context("spawn")
    n_workers = min(workers, len(tasks))
    task_q: mp.Queue = ctx.Queue()
    result_q: mp.Queue = ctx.Queue()

    for task in tasks:
        task_q.put(task)
    for _ in range(n_workers):
        task_q.put(None)

    procs = [
        ctx.Process(
            target=_worker_loop,
            args=(task_q, result_q, specs, str(stockfish_path)),
        )
        for _ in range(n_workers)
    ]
    for proc in procs:
        proc.start()

    first_err: str | None = None
    try:
        for _ in range(len(tasks)):
            status, payload, plies = result_q.get()
            if status == "err":
                if first_err is None:
                    first_err = str(payload)
                continue
            rec: GameRecord = payload
            store.save_game(rec, plies or None)
            completed.append(rec)
            if on_game_complete:
                on_game_complete(rec)
    finally:
        for proc in procs:
            proc.join(timeout=15)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=5)
        task_q.close()
        result_q.close()

    if first_err is not None:
        raise RuntimeError(f"Worker error during match execution: {first_err}")

    return completed
