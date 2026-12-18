"""Step 1 single-move probe suite: sanity checks, order-flip bias, and Lichess Win% drop."""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections import defaultdict
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import chess
import chess.engine
import numpy as np

from decision_chess.bots.base import BotAdapter
from decision_chess.openings import Opening
from decision_chess.representations import PRIMARY_TRACK
from decision_chess.storage import BenchmarkStore, ProbeRecord, utc_now_iso

LICHESS_CP_K = 0.00368208


def cp_to_win_pct(cp: float) -> float:
    """Lichess sigmoid mapping centipawns (side-to-move POV) to Win% in [0, 100]."""
    z = max(-40.0, min(40.0, -LICHESS_CP_K * cp))
    return 50.0 + 50.0 * (2.0 / (1.0 + math.exp(z)) - 1.0)


def pov_score_to_win_pct(score: chess.engine.PovScore, turn: chess.Color) -> float:
    """Convert a python-chess PovScore to side-to-move Win% in [0, 100]."""
    rel = score.pov(turn)
    if rel.is_mate():
        mate = rel.mate()
        if mate is None:
            return 50.0
        return 100.0 if mate > 0 else 0.0
    cp = rel.score()
    return cp_to_win_pct(float(cp if cp is not None else 0))


@dataclass(frozen=True, slots=True)
class ProbePosition:
    """Saved board position with precomputed Stockfish Win% for every legal move."""

    position_id: str
    fen: str
    best_uci: str
    best_win_pct: float
    move_win_pcts: dict[str, float]  # uci -> side-to-move Win% after move
    ply_from_start: int
    source_opening: str


@dataclass(frozen=True, slots=True)
class ProbeBotSummary:
    """Aggregated Step 1 probe diagnostics for one bot."""

    bot_id: str
    track: str
    trials: int
    positions: int
    mean_win_pct_drop: float
    median_win_pct_drop: float
    top1_pct: float
    top3_pct: float
    order_flip_rate: float | None
    mean_latency_ms: float
    total_cost_usd: float


def make_probe_id(track: str, bot_id: str, position_id: str, shuffle_seed: int) -> str:
    raw = f"{track}|{bot_id}|{position_id}|{shuffle_seed}"
    return f"p_{hashlib.sha256(raw.encode('utf-8')).hexdigest()[:16]}"


def generate_probe_suite(
    stockfish_path: str | Path,
    openings: list[Opening],
    *,
    count: int = 30,
    eval_depth: int = 12,
    min_legal_moves: int = 12,
    max_abs_eval_cp: int = 300,
    seed: int = 42,
) -> list[ProbePosition]:
    """Generate ``count`` diverse middlegame/tactical positions with full MultiPV Win% labels."""
    rng = random.Random(seed)
    probes: list[ProbePosition] = []
    seen_fens: set[str] = set()

    engine = chess.engine.SimpleEngine.popen_uci(str(stockfish_path))
    engine.configure({"Threads": 1, "Hash": 32})
    try:
        walk_limit = chess.engine.Limit(depth=5)
        grade_limit = chess.engine.Limit(depth=eval_depth)

        attempts = 0
        max_attempts = count * 10
        while len(probes) < count and attempts < max_attempts:
            op = openings[attempts % len(openings)]
            attempts += 1

            board = chess.Board(op.fen)
            extra_plies = rng.randint(6, 36)
            for _ in range(extra_plies):
                if board.is_game_over():
                    break
                legal = list(board.legal_moves)
                k = min(5, len(legal))
                infos = engine.analyse(board, walk_limit, multipv=k)
                if isinstance(infos, dict):
                    infos = [infos]
                pvs = [info["pv"][0] for info in infos if info.get("pv")]
                mv = rng.choice(pvs) if pvs else rng.choice(legal)
                board.push(mv)

            if board.is_game_over():
                continue
            legal_moves = list(board.legal_moves)
            if len(legal_moves) < min_legal_moves:
                continue

            fen_key = " ".join(board.fen().split(" ")[:4])
            if fen_key in seen_fens:
                continue

            infos = engine.analyse(board, grade_limit, multipv=len(legal_moves))
            if isinstance(infos, dict):
                infos = [infos]
            infos_sorted = sorted(infos, key=lambda info: info.get("multipv", 9999))

            # Check the position is still competitively alive (not already dead lost/won).
            top_score = infos_sorted[0].get("score")
            if top_score is None:
                continue
            top_rel = top_score.pov(board.turn)
            if top_rel.is_mate():
                continue
            top_cp = top_rel.score()
            if top_cp is None or abs(top_cp) > max_abs_eval_cp:
                continue

            move_win_pcts: dict[str, float] = {}
            for info in infos_sorted:
                pv = info.get("pv")
                sc = info.get("score")
                if not pv or sc is None:
                    continue
                uci = pv[0].uci()
                if uci not in move_win_pcts:
                    move_win_pcts[uci] = round(pov_score_to_win_pct(sc, board.turn), 4)

            if len(move_win_pcts) != len(legal_moves):
                continue

            best_uci, best_win = max(move_win_pcts.items(), key=lambda kv: kv[1])
            seen_fens.add(fen_key)
            idx = len(probes) + 1
            probes.append(
                ProbePosition(
                    position_id=f"probe_{idx:03d}",
                    fen=board.fen(),
                    best_uci=best_uci,
                    best_win_pct=best_win,
                    move_win_pcts=move_win_pcts,
                    ply_from_start=len(op.moves_uci) + extra_plies,
                    source_opening=op.opening_id,
                )
            )
    finally:
        engine.quit()

    if len(probes) < count:
        raise RuntimeError(f"Only generated {len(probes)}/{count} probe positions.")
    return probes


def save_probes(probes: list[ProbePosition], path: str | Path) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for p in probes:
            fh.write(json.dumps(asdict(p)) + "\n")


def load_probes(path: str | Path) -> list[ProbePosition]:
    probes: list[ProbePosition] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            probes.append(
                ProbePosition(
                    position_id=d["position_id"],
                    fen=d["fen"],
                    best_uci=d["best_uci"],
                    best_win_pct=float(d["best_win_pct"]),
                    move_win_pcts={k: float(v) for k, v in d["move_win_pcts"].items()},
                    ply_from_start=int(d["ply_from_start"]),
                    source_opening=str(d["source_opening"]),
                )
            )
    return probes


def run_probe_suite(
    bots: list[BotAdapter],
    probes: list[ProbePosition],
    store: BenchmarkStore,
    *,
    track: str = PRIMARY_TRACK,
    shuffle_seeds: tuple[int, ...] = (101, 202),
    on_trial_complete: Callable[[ProbeRecord], None] | None = None,
) -> list[ProbeRecord]:
    """Run every bot on every (probe, shuffle_seed) trial and persist to SQLite."""
    existing = store.existing_probe_keys(track=track)
    created: list[ProbeRecord] = []

    for bot in bots:
        with bot:
            for probe in probes:
                board = chess.Board(probe.fen)
                base_legal = list(board.legal_moves)
                for s_seed in shuffle_seeds:
                    key = (bot.bot_id, probe.position_id, s_seed)
                    if key in existing:
                        continue

                    legal = list(base_legal)
                    shuffler = random.Random(
                        int.from_bytes(
                            hashlib.blake2b(
                                f"{probe.position_id}|{s_seed}".encode(),
                                digest_size=8,
                            ).digest(),
                            "big",
                        )
                    )
                    shuffler.shuffle(legal)

                    move_rng = random.Random(
                        int.from_bytes(
                            hashlib.blake2b(
                                f"{bot.bot_id}|{probe.position_id}|{s_seed}".encode(),
                                digest_size=8,
                            ).digest(),
                            "big",
                        )
                    )
                    res = bot.select_move(board, legal, move_rng)
                    chosen_uci = res.move.uci()
                    chosen_win = probe.move_win_pcts.get(chosen_uci)
                    win_drop = (
                        max(0.0, probe.best_win_pct - chosen_win)
                        if chosen_win is not None
                        else None
                    )

                    rec = ProbeRecord(
                        probe_id=make_probe_id(track, bot.bot_id, probe.position_id, s_seed),
                        track=track,
                        bot_id=bot.bot_id,
                        position_id=probe.position_id,
                        shuffle_seed=s_seed,
                        chosen_uci=chosen_uci,
                        win_pct_drop=round(win_drop, 4) if win_drop is not None else None,
                        latency_ms=res.latency_ms,
                        cost_usd=res.cost_usd,
                        probs=res.probs,
                        created_at=utc_now_iso(),
                    )
                    store.save_probe(rec)
                    existing.add(key)
                    created.append(rec)
                    if on_trial_complete:
                        on_trial_complete(rec)

    return created


def summarize_probes(
    records: list[ProbeRecord],
    probes: list[ProbePosition],
) -> list[ProbeBotSummary]:
    """Compute per-bot Win% drop, Top-1/Top-3 agreement, and order-flip rate."""
    probe_map = {p.position_id: p for p in probes}
    top3_map: dict[str, set[str]] = {}
    for p in probes:
        ranked = sorted(p.move_win_pcts.items(), key=lambda kv: kv[1], reverse=True)
        top3_map[p.position_id] = {uci for uci, _ in ranked[:3]}

    grouped: dict[tuple[str, str], list[ProbeRecord]] = defaultdict(list)
    for rec in records:
        grouped[(rec.track, rec.bot_id)].append(rec)

    summaries: list[ProbeBotSummary] = []
    for (track, bot_id), recs in grouped.items():
        drops = [r.win_pct_drop for r in recs if r.win_pct_drop is not None]
        top1_hits = 0
        top3_hits = 0
        by_pos: dict[str, list[str]] = defaultdict(list)
        for r in recs:
            p = probe_map.get(r.position_id)
            if p is not None:
                if r.chosen_uci == p.best_uci:
                    top1_hits += 1
                if r.chosen_uci in top3_map[r.position_id]:
                    top3_hits += 1
            by_pos[r.position_id].append(r.chosen_uci)

        # Order-flip rate: fraction of positions with >=2 shuffles where picks differed.
        paired_positions = [moves for moves in by_pos.values() if len(moves) >= 2]
        if paired_positions:
            flips = sum(1 for moves in paired_positions if len(set(moves)) > 1)
            flip_rate: float | None = 100.0 * flips / len(paired_positions)
        else:
            flip_rate = None

        n = len(recs)
        summaries.append(
            ProbeBotSummary(
                bot_id=bot_id,
                track=track,
                trials=n,
                positions=len(by_pos),
                mean_win_pct_drop=float(np.mean(drops)) if drops else float("nan"),
                median_win_pct_drop=float(np.median(drops)) if drops else float("nan"),
                top1_pct=100.0 * top1_hits / n if n else 0.0,
                top3_pct=100.0 * top3_hits / n if n else 0.0,
                order_flip_rate=flip_rate,
                mean_latency_ms=float(np.mean([r.latency_ms for r in recs])) if n else 0.0,
                total_cost_usd=float(sum(r.cost_usd for r in recs)),
            )
        )

    summaries.sort(key=lambda s: s.mean_win_pct_drop)
    return summaries
