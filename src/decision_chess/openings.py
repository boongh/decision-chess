"""Balanced opening book loader and Stockfish-verified 8-ply generator."""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import chess
import chess.engine


@dataclass(frozen=True, slots=True)
class Opening:
    """A single starting board position for color-paired benchmark games."""

    opening_id: str
    fen: str
    moves_uci: list[str]
    eval_cp: int
    family: str = ""


# Diverse 2-to-4 ply standard opening trunks (UCI notation).
# Expanded deterministically to 8 plies with Stockfish-verified balanced continuations.
OPENING_TRUNKS: list[tuple[str, list[str]]] = [
    ("open_e4_e5_nf3_nc6", ["e2e4", "e7e5", "g1f3", "b8c6"]),
    ("petrov", ["e2e4", "e7e5", "g1f3", "g8f6"]),
    ("philidor", ["e2e4", "e7e5", "g1f3", "d7d6"]),
    ("vienna", ["e2e4", "e7e5", "b1c3", "g8f6"]),
    ("bishop_opening", ["e2e4", "e7e5", "f1c4", "g8f6"]),
    ("sicilian_open", ["e2e4", "c7c5", "g1f3", "d7d6"]),
    ("sicilian_nc6", ["e2e4", "c7c5", "g1f3", "b8c6"]),
    ("sicilian_e6", ["e2e4", "c7c5", "g1f3", "e7e6"]),
    ("sicilian_closed", ["e2e4", "c7c5", "b1c3", "b8c6"]),
    ("sicilian_alapin", ["e2e4", "c7c5", "c2c3", "g8f6"]),
    ("french_classical", ["e2e4", "e7e6", "d2d4", "d7d5"]),
    ("french_kia", ["e2e4", "e7e6", "d2d3", "d7d5"]),
    ("caro_kann", ["e2e4", "c7c6", "d2d4", "d7d5"]),
    ("caro_kann_two_knights", ["e2e4", "c7c6", "b1c3", "d7d5"]),
    ("scandinavian", ["e2e4", "d7d5", "e4d5", "d8d5"]),
    ("pirc", ["e2e4", "d7d6", "d2d4", "g8f6"]),
    ("modern", ["e2e4", "g7g6", "d2d4", "f8g7"]),
    ("alekhine", ["e2e4", "g8f6", "e4e5", "f6d5"]),
    ("qgd", ["d2d4", "d7d5", "c2c4", "e7e6"]),
    ("slav", ["d2d4", "d7d5", "c2c4", "c7c6"]),
    ("qga", ["d2d4", "d7d5", "c2c4", "d5c4"]),
    ("london", ["d2d4", "d7d5", "c1f4", "g8f6"]),
    ("colle", ["d2d4", "d7d5", "g1f3", "g8f6"]),
    ("indian_c4_e6", ["d2d4", "g8f6", "c2c4", "e7e6"]),
    ("indian_c4_g6", ["d2d4", "g8f6", "c2c4", "g7g6"]),
    ("indian_nf3_d5", ["d2d4", "g8f6", "g1f3", "d7d5"]),
    ("indian_nf3_e6", ["d2d4", "g8f6", "g1f3", "e7e6"]),
    ("indian_bf4", ["d2d4", "g8f6", "c1f4", "d7d5"]),
    ("dutch", ["d2d4", "f7f5", "g2g3", "g8f6"]),
    ("english_c5", ["c2c4", "c7c5", "b1c3", "b8c6"]),
    ("english_e5", ["c2c4", "e7e5", "b1c3", "g8f6"]),
    ("english_nf6", ["c2c4", "g8f6", "b1c3", "e7e6"]),
    ("reti_d5", ["g1f3", "d7d5", "g2g3", "g8f6"]),
    ("reti_nf6", ["g1f3", "g8f6", "c2c4", "g7g6"]),
    ("catalan", ["d2d4", "g8f6", "c2c4", "e7e6"]),
    ("nimzo_larsen", ["b2b3", "e7e5", "c1b2", "b8c6"]),
]


def _fen_key(board: chess.Board) -> str:
    """Position deduplication key (piece placement, turn, castling, ep)."""
    return " ".join(board.fen().split(" ")[:4])


def _white_cp(score: chess.engine.PovScore) -> int | None:
    """Return centipawn score from White's perspective, or None if mate."""
    pov = score.white()
    if pov.is_mate():
        return None
    return pov.score()


def generate_balanced_openings(
    stockfish_path: str | Path,
    count: int = 120,
    plies: int = 8,
    max_abs_cp: int = 50,
    expand_depth: int = 6,
    verify_depth: int = 10,
    seed: int = 42,
) -> list[Opening]:
    """Generate ``count`` unique balanced openings of length ``plies``.

    Expands standard opening trunks using Stockfish MultiPV to pick realistic
    continuations, then verifies each final position is within ``[-max_abs_cp, +max_abs_cp]``.
    """
    rng = random.Random(seed)
    openings: list[Opening] = []
    seen_fens: set[str] = set()

    engine = chess.engine.SimpleEngine.popen_uci(str(stockfish_path))
    engine.configure({"Threads": 1, "Hash": 16})
    try:
        expand_limit = chess.engine.Limit(depth=expand_depth)
        verify_limit = chess.engine.Limit(depth=verify_depth)

        attempts = 0
        max_attempts = count * 12
        while len(openings) < count and attempts < max_attempts:
            family, trunk = OPENING_TRUNKS[attempts % len(OPENING_TRUNKS)]
            attempts += 1

            board = chess.Board()
            moves_uci: list[str] = []
            valid = True
            for uci in trunk:
                mv = chess.Move.from_uci(uci)
                if mv not in board.legal_moves:
                    valid = False
                    break
                board.push(mv)
                moves_uci.append(uci)
            if not valid:
                continue

            while len(moves_uci) < plies and not board.is_game_over():
                k = min(6, board.legal_moves.count())
                infos = engine.analyse(board, expand_limit, multipv=k)
                if isinstance(infos, dict):
                    infos = [infos]

                candidates: list[chess.Move] = []
                for info in infos:
                    pv = info.get("pv")
                    score = info.get("score")
                    if not pv or score is None:
                        continue
                    cp = _white_cp(score)
                    if cp is not None and abs(cp) <= max_abs_cp + 30:
                        candidates.append(pv[0])

                if not candidates:
                    valid = False
                    break
                chosen = rng.choice(candidates)
                board.push(chosen)
                moves_uci.append(chosen.uci())

            if not valid or len(moves_uci) != plies or board.is_game_over():
                continue

            key = _fen_key(board)
            if key in seen_fens:
                continue

            verify_info = engine.analyse(board, verify_limit)
            score = verify_info.get("score")
            if score is None:
                continue
            cp = _white_cp(score)
            if cp is None or abs(cp) > max_abs_cp:
                continue

            seen_fens.add(key)
            idx = len(openings) + 1
            openings.append(
                Opening(
                    opening_id=f"op_{idx:04d}",
                    fen=board.fen(),
                    moves_uci=moves_uci,
                    eval_cp=cp,
                    family=family,
                )
            )
    finally:
        engine.quit()

    if len(openings) < count:
        raise RuntimeError(
            f"Only generated {len(openings)}/{count} balanced openings after {attempts} attempts."
        )
    return openings


def save_openings(openings: list[Opening], path: str | Path) -> None:
    """Save openings as JSONL (one JSON object per line)."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for op in openings:
            fh.write(json.dumps(asdict(op)) + "\n")


def load_openings(path: str | Path) -> list[Opening]:
    """Load openings from a JSONL file."""
    openings: list[Opening] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            openings.append(
                Opening(
                    opening_id=data["opening_id"],
                    fen=data["fen"],
                    moves_uci=list(data["moves_uci"]),
                    eval_cp=int(data["eval_cp"]),
                    family=data.get("family", ""),
                )
            )
    return openings
