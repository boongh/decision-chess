"""Versioned board-state and legal-move representation tracks for decision models.

Avoids prose move annotations ("captures knight", "gives check") so benchmarks
measure board understanding rather than reading comprehension.
"""

from __future__ import annotations

from dataclasses import dataclass

import chess


@dataclass(frozen=True, slots=True)
class FormattedPrompt:
    """Serialized board state and ordered choice map for one chess position."""

    track: str
    state: str
    instructions: str
    criteria: dict[str, str]  # ordered label -> label (preserves runner shuffle)
    label_to_move: dict[str, chess.Move]
    move_to_label: dict[str, str]  # uci -> label


TRACK_INSTRUCTIONS = (
    "Select the single strongest legal chess move for the side to move."
)


def render_ascii_board(board: chess.Board) -> str:
    """Render a labeled 8x8 ASCII board (uppercase=White, lowercase=Black)."""
    rows: list[str] = []
    for rank in range(7, -1, -1):
        cells: list[str] = []
        for file_idx in range(8):
            piece = board.piece_at(chess.square(file_idx, rank))
            cells.append(piece.symbol() if piece is not None else ".")
        rows.append(f"{rank + 1} | " + " ".join(cells))
    rows.append("  +----------------")
    rows.append("    a b c d e f g h")
    return "\n".join(rows)


def _castling_str(board: chess.Board) -> str:
    parts: list[str] = []
    if board.has_kingside_castling_rights(chess.WHITE):
        parts.append("K")
    if board.has_queenside_castling_rights(chess.WHITE):
        parts.append("Q")
    if board.has_kingside_castling_rights(chess.BLACK):
        parts.append("k")
    if board.has_queenside_castling_rights(chess.BLACK):
        parts.append("q")
    return "".join(parts) if parts else "-"


PRIMARY_TRACK = "ascii_san_v1"


def format_position(
    board: chess.Board,
    legal_moves: list[chess.Move],
    track: str = PRIMARY_TRACK,
) -> FormattedPrompt:
    """Format a board and pre-shuffled legal moves under a versioned track.

    Supported tracks:
    - ``fen_uci_v1``: Raw FEN string + UCI move labels (e.g. ``e2e4``, ``g1f3``).
    - ``ascii_san_v1``: Labeled ASCII board + metadata + SAN move labels (e.g. ``e4``, ``Nf3``).
    """
    side = "White" if board.turn == chess.WHITE else "Black"

    if track == "fen_uci_v1":
        state = f"FEN: {board.fen()}\nSide to move: {side}"
        criteria: dict[str, str] = {}
        label_to_move: dict[str, chess.Move] = {}
        move_to_label: dict[str, str] = {}
        for mv in legal_moves:
            label = mv.uci()
            criteria[label] = label
            label_to_move[label] = mv
            move_to_label[label] = label
        return FormattedPrompt(
            track=track,
            state=state,
            instructions=TRACK_INSTRUCTIONS,
            criteria=criteria,
            label_to_move=label_to_move,
            move_to_label=move_to_label,
        )

    if track == "ascii_san_v1":
        ep = chess.square_name(board.ep_square) if board.ep_square is not None else "-"
        state = (
            f"{render_ascii_board(board)}\n"
            f"Side to move: {side} (Uppercase=White, lowercase=Black)\n"
            f"Castling: {_castling_str(board)} | En passant: {ep} | "
            f"Fullmove: {board.fullmove_number}\n"
            f"FEN: {board.fen()}"
        )
        criteria = {}
        label_to_move = {}
        move_to_label = {}
        for mv in legal_moves:
            label = board.san(mv)
            criteria[label] = label
            label_to_move[label] = mv
            move_to_label[mv.uci()] = label
        return FormattedPrompt(
            track=track,
            state=state,
            instructions=TRACK_INSTRUCTIONS,
            criteria=criteria,
            label_to_move=label_to_move,
            move_to_label=move_to_label,
        )

    raise ValueError(f"Unknown representation track: {track!r}")
