"""Rank-alignment and probability-calibration analysis against Stockfish MultiPV rankings."""

from __future__ import annotations

import logging
import math
import multiprocessing as mp
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import chess
import chess.engine
import numpy as np
from scipy.stats import kendalltau, spearmanr

from decision_chess.probes import pov_score_to_win_pct
from decision_chess.storage import BenchmarkStore, PositionEvalRecord, utc_now_iso

GOOD_MOVE_DROP_THRESHOLD = 2.0  # <= 2.0% Win% drop from Stockfish best
BLUNDER_DROP_THRESHOLD = 10.0  # >= 10.0% Win% drop from Stockfish best
BEST_TIE_EPS = 0.05  # moves within 0.05% Win% of best count as tied #1


@dataclass(frozen=True, slots=True)
class TurnSample:
    """Single evaluated turn with full legal-move model probabilities and Stockfish Win%."""

    bot_id: str
    track: str
    chosen_uci: str
    probs: dict[str, float]
    move_win_pcts: dict[str, float]
    ply_index: int | None = None


@dataclass(frozen=True, slots=True)
class ReliabilityBin:
    """Calibration statistics inside one confidence interval [bin_low, bin_high]."""

    bin_low: float
    bin_high: float
    count: int
    mean_conf: float
    good_move_acc: float
    top1_acc: float
    mean_win_drop: float


@dataclass(frozen=True, slots=True)
class BotCalibrationSummary:
    """Full rank-alignment and probability-calibration summary for one (bot_id, track)."""

    bot_id: str
    track: str
    turns: int
    # Rank alignment (model prob ordering vs Stockfish Win% ordering)
    spearman_rho: float
    kendall_tau: float
    ndcg_at_5: float
    p_top1: float  # % probability mass on Stockfish #1 move(s)
    p_top3: float  # % probability mass on Stockfish top-3 moves
    p_good: float  # % probability mass on good moves (<= 2% Win% drop)
    p_blunder: float  # % probability mass on blunders (>= 10% Win% drop)
    argmax_win_drop: float
    expected_win_drop: float
    top1_acc: float  # % turns where argmax pick is Stockfish #1
    good_move_acc: float  # % turns where argmax pick has <= 2% Win% drop
    # Probability calibration (stated confidence vs empirical accuracy)
    nll_best: float  # -ln P(SF best move), lower = better
    nll_good: float  # -ln P(any good move <= 2% drop), lower = better
    brier_full: float  # multiclass Brier score vs SF #1, lower = better
    brier_top_good: float  # (p_max - 1[top pick is good])^2
    ece_top_good: float  # Expected Calibration Error (10 bins) for "top pick is good"
    ece_top_best: float  # Expected Calibration Error (10 bins) for "top pick is SF #1"
    mean_top_conf: float  # average p_max (%)
    overconf_gap_good: float  # mean_top_conf - good_move_acc (percentage points)
    overconf_gap_best: float  # mean_top_conf - top1_acc (percentage points)
    norm_entropy: float  # H(P) / ln(k) in [0, 1]
    conf_drop_corr: float | None  # Spearman(p_max, argmax_win_drop); negative = better calibrated
    reliability_bins: list[ReliabilityBin] = field(default_factory=list)


def _ndcg_at_k(
    moves: list[str],
    probs: np.ndarray,
    drops: np.ndarray,
    k: int = 5,
) -> float:
    """NDCG@k using graded relevance rel = max(0, 1 - drop / 20.0)."""
    relevances = np.maximum(0.0, 1.0 - drops / 20.0)
    top_k = min(k, len(moves))
    discounts = np.log2(np.arange(2, top_k + 2, dtype=np.float64))

    ideal_order = np.argsort(-relevances)[:top_k]
    idcg = float(np.sum((2.0 ** relevances[ideal_order] - 1.0) / discounts))
    if idcg <= 1e-12:
        return 1.0

    # Break probability ties deterministically by move order.
    pred_order = np.argsort(-probs, kind="stable")[:top_k]
    dcg = float(np.sum((2.0 ** relevances[pred_order] - 1.0) / discounts))
    return dcg / idcg


def _compute_ece(confs: np.ndarray, outcomes: np.ndarray, n_bins: int = 10) -> float:
    """Standard Expected Calibration Error across ``n_bins`` equal-width bins in [0, 1]."""
    n = len(confs)
    if n == 0:
        return float("nan")
    ece = 0.0
    for i in range(n_bins):
        lo = i / n_bins
        hi = (i + 1) / n_bins
        mask = (confs >= lo) & (confs <= hi if i == n_bins - 1 else confs < hi)
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        ece += (cnt / n) * abs(float(np.mean(confs[mask])) - float(np.mean(outcomes[mask])))
    return 100.0 * ece


def _build_reliability_bins(
    confs: np.ndarray,
    good_hits: np.ndarray,
    best_hits: np.ndarray,
    drops: np.ndarray,
    n_bins: int = 5,
) -> list[ReliabilityBin]:
    bins: list[ReliabilityBin] = []
    for i in range(n_bins):
        lo = i / n_bins
        hi = (i + 1) / n_bins
        mask = (confs >= lo) & (confs <= hi if i == n_bins - 1 else confs < hi)
        cnt = int(np.sum(mask))
        if cnt == 0:
            bins.append(
                ReliabilityBin(
                    bin_low=lo * 100.0,
                    bin_high=hi * 100.0,
                    count=0,
                    mean_conf=float("nan"),
                    good_move_acc=float("nan"),
                    top1_acc=float("nan"),
                    mean_win_drop=float("nan"),
                )
            )
            continue
        bins.append(
            ReliabilityBin(
                bin_low=lo * 100.0,
                bin_high=hi * 100.0,
                count=cnt,
                mean_conf=100.0 * float(np.mean(confs[mask])),
                good_move_acc=100.0 * float(np.mean(good_hits[mask])),
                top1_acc=100.0 * float(np.mean(best_hits[mask])),
                mean_win_drop=float(np.mean(drops[mask])),
            )
        )
    return bins


def evaluate_calibration(samples: list[TurnSample]) -> list[BotCalibrationSummary]:
    """Compute rank-alignment and probability-calibration metrics grouped by (bot_id, track)."""
    grouped: dict[tuple[str, str], list[TurnSample]] = defaultdict(list)
    for s in samples:
        if len(s.move_win_pcts) < 2 or not s.probs:
            continue
        grouped[(s.bot_id, s.track)].append(s)

    summaries: list[BotCalibrationSummary] = []
    for (bot_id, track), turns in grouped.items():
        spearmans: list[float] = []
        kendalls: list[float] = []
        ndcgs: list[float] = []
        p_top1s: list[float] = []
        p_top3s: list[float] = []
        p_goods: list[float] = []
        p_blunders: list[float] = []
        argmax_drops: list[float] = []
        expected_drops: list[float] = []
        top1_hits: list[float] = []
        good_hits: list[float] = []
        nll_bests: list[float] = []
        nll_goods: list[float] = []
        brier_fulls: list[float] = []
        brier_top_goods: list[float] = []
        top_confs: list[float] = []
        entropies: list[float] = []

        for t in turns:
            moves = list(t.move_win_pcts.keys())
            k = len(moves)
            sf_wins = np.array([t.move_win_pcts[m] for m in moves], dtype=np.float64)
            best_win = float(np.max(sf_wins))
            drops = np.maximum(0.0, best_win - sf_wins)

            raw_p = np.array([max(0.0, float(t.probs.get(m, 0.0))) for m in moves], dtype=np.float64)
            p_sum = float(np.sum(raw_p))
            if p_sum <= 1e-12:
                probs = np.full(k, 1.0 / k, dtype=np.float64)
            else:
                probs = raw_p / p_sum

            # Rank correlations (constant arrays -> 0.0)
            if np.std(probs) < 1e-12 or np.std(sf_wins) < 1e-12:
                spearmans.append(0.0)
                kendalls.append(0.0)
            else:
                sp = float(spearmanr(probs, sf_wins).statistic)
                kt = float(kendalltau(probs, sf_wins).statistic)
                spearmans.append(0.0 if math.isnan(sp) else sp)
                kendalls.append(0.0 if math.isnan(kt) else kt)

            ndcgs.append(_ndcg_at_k(moves, probs, drops, k=5))

            # Stockfish move buckets
            best_mask = drops <= BEST_TIE_EPS
            sf_rank_order = np.argsort(-sf_wins)
            top3_mask = np.zeros(k, dtype=bool)
            top3_mask[sf_rank_order[: min(3, k)]] = True
            good_mask = drops <= GOOD_MOVE_DROP_THRESHOLD
            blunder_mask = drops >= BLUNDER_DROP_THRESHOLD

            p_best_mass = float(np.sum(probs[best_mask]))
            p_top3_mass = float(np.sum(probs[top3_mask]))
            p_good_mass = float(np.sum(probs[good_mask]))
            p_blunder_mass = float(np.sum(probs[blunder_mask]))

            p_top1s.append(100.0 * p_best_mass)
            p_top3s.append(100.0 * p_top3_mass)
            p_goods.append(100.0 * p_good_mass)
            p_blunders.append(100.0 * p_blunder_mass)

            # Chosen move quality & confidence
            if t.chosen_uci in t.move_win_pcts:
                chosen_idx = moves.index(t.chosen_uci)
            else:
                chosen_idx = int(np.argmax(probs))

            c_drop = float(drops[chosen_idx])
            c_conf = float(probs[chosen_idx])
            c_is_best = 1.0 if bool(best_mask[chosen_idx]) else 0.0
            c_is_good = 1.0 if bool(good_mask[chosen_idx]) else 0.0

            argmax_drops.append(c_drop)
            expected_drops.append(float(np.sum(probs * drops)))
            top1_hits.append(c_is_best)
            good_hits.append(c_is_good)
            top_confs.append(c_conf)

            # Proper scoring rules
            nll_bests.append(-math.log(max(p_best_mass, 1e-6)))
            nll_goods.append(-math.log(max(p_good_mass, 1e-6)))

            # Multiclass Brier against primary Stockfish #1 move (normalized target if ties)
            target_vec = best_mask.astype(np.float64)
            target_vec /= float(np.sum(target_vec))
            brier_fulls.append(float(np.sum((probs - target_vec) ** 2)))
            brier_top_goods.append((c_conf - c_is_good) ** 2)

            # Normalized Shannon entropy H(P) / ln(k)
            nz = probs[probs > 1e-12]
            ent = -float(np.sum(nz * np.log(nz)))
            entropies.append(ent / math.log(k))

        confs_arr = np.array(top_confs, dtype=np.float64)
        good_arr = np.array(good_hits, dtype=np.float64)
        best_arr = np.array(top1_hits, dtype=np.float64)
        drops_arr = np.array(argmax_drops, dtype=np.float64)

        if len(confs_arr) >= 5 and np.std(confs_arr) > 1e-12 and np.std(drops_arr) > 1e-12:
            cd_corr_raw = float(spearmanr(confs_arr, drops_arr).statistic)
            conf_drop_corr: float | None = None if math.isnan(cd_corr_raw) else cd_corr_raw
        else:
            conf_drop_corr = None

        mean_conf_pct = 100.0 * float(np.mean(confs_arr))
        good_acc_pct = 100.0 * float(np.mean(good_arr))
        top1_acc_pct = 100.0 * float(np.mean(best_arr))

        summaries.append(
            BotCalibrationSummary(
                bot_id=bot_id,
                track=track,
                turns=len(turns),
                spearman_rho=float(np.mean(spearmans)),
                kendall_tau=float(np.mean(kendalls)),
                ndcg_at_5=float(np.mean(ndcgs)),
                p_top1=float(np.mean(p_top1s)),
                p_top3=float(np.mean(p_top3s)),
                p_good=float(np.mean(p_goods)),
                p_blunder=float(np.mean(p_blunders)),
                argmax_win_drop=float(np.mean(drops_arr)),
                expected_win_drop=float(np.mean(expected_drops)),
                top1_acc=top1_acc_pct,
                good_move_acc=good_acc_pct,
                nll_best=float(np.mean(nll_bests)),
                nll_good=float(np.mean(nll_goods)),
                brier_full=float(np.mean(brier_fulls)),
                brier_top_good=float(np.mean(brier_top_goods)),
                ece_top_good=_compute_ece(confs_arr, good_arr, n_bins=10),
                ece_top_best=_compute_ece(confs_arr, best_arr, n_bins=10),
                mean_top_conf=mean_conf_pct,
                overconf_gap_good=mean_conf_pct - good_acc_pct,
                overconf_gap_best=mean_conf_pct - top1_acc_pct,
                norm_entropy=float(np.mean(entropies)),
                conf_drop_corr=conf_drop_corr,
                reliability_bins=_build_reliability_bins(confs_arr, good_arr, best_arr, drops_arr),
            )
        )

    summaries.sort(key=lambda s: s.ndcg_at_5, reverse=True)
    return summaries


# --- Multi-process Stockfish MultiPV=all batch grader for Phase 2 tournament plies ---


def _grade_worker_loop(
    fen_q: mp.Queue,
    res_q: mp.Queue,
    stockfish_path: str,
    depth: int,
) -> None:
    logger = logging.getLogger(__name__)
    engine = chess.engine.SimpleEngine.popen_uci(stockfish_path)
    engine.configure({"Threads": 1, "Hash": 16})
    limit = chess.engine.Limit(depth=depth)
    try:
        while True:
            fen = fen_q.get()
            if fen is None:
                break
            try:
                board = chess.Board(fen)
                legal_moves = list(board.legal_moves)
                if len(legal_moves) < 2:
                    res_q.put(("skip", fen))
                    continue

                infos = engine.analyse(board, limit, multipv=len(legal_moves))
                if isinstance(infos, dict):
                    infos = [infos]
                infos_sorted = sorted(infos, key=lambda info: info.get("multipv", 9999))

                move_win_pcts: dict[str, float] = {}
                for info in infos_sorted:
                    pv = info.get("pv")
                    sc = info.get("score")
                    if not pv or sc is None:
                        continue
                    uci = pv[0].uci()
                    if uci not in move_win_pcts:
                        move_win_pcts[uci] = round(pov_score_to_win_pct(sc, board.turn), 4)

                if not move_win_pcts:
                    res_q.put(("skip", fen))
                    continue

                best_uci, best_win = max(move_win_pcts.items(), key=lambda kv: kv[1])
                ev = PositionEvalRecord(
                    fen=fen,
                    depth=depth,
                    best_uci=best_uci,
                    best_win_pct=best_win,
                    move_win_pcts=move_win_pcts,
                    created_at=utc_now_iso(),
                )
                res_q.put(("ok", ev))
            except Exception as exc:  # noqa: BLE001 — forward worker error cleanly
                res_q.put(("err", f"{fen}: {exc!r}"))
    finally:
        try:
            engine.quit()
        except OSError:
            logger.debug("Error quitting Stockfish grade worker", exc_info=True)


def grade_positions_parallel(
    fens: list[str],
    *,
    stockfish_path: str | Path,
    store: BenchmarkStore,
    depth: int = 10,
    workers: int = 8,
    commit_batch: int = 50,
    on_progress: Callable[[int], None] | None = None,
) -> dict[str, PositionEvalRecord]:
    """Grade uncached non-forced FENs with Stockfish MultiPV=all and persist to SQLite."""
    unique_fens = list(dict.fromkeys(fens))
    cached = store.fetch_position_evals(depth=depth, fens=unique_fens)
    todo = [f for f in unique_fens if f not in cached and chess.Board(f).legal_moves.count() >= 2]
    if not todo:
        return cached

    ctx = mp.get_context("spawn")
    n_workers = max(1, min(workers, len(todo)))
    fen_q: mp.Queue = ctx.Queue()
    res_q: mp.Queue = ctx.Queue()

    for fen in todo:
        fen_q.put(fen)
    for _ in range(n_workers):
        fen_q.put(None)

    procs = [
        ctx.Process(
            target=_grade_worker_loop,
            args=(fen_q, res_q, str(stockfish_path), depth),
        )
        for _ in range(n_workers)
    ]
    for p in procs:
        p.start()

    buffer: list[PositionEvalRecord] = []
    first_err: str | None = None
    try:
        for _ in range(len(todo)):
            status, payload = res_q.get()
            if status == "ok":
                ev: PositionEvalRecord = payload
                cached[ev.fen] = ev
                buffer.append(ev)
                if len(buffer) >= commit_batch:
                    store.save_position_evals(buffer)
                    buffer.clear()
            elif status == "err" and first_err is None:
                first_err = str(payload)
            if on_progress:
                on_progress(1)
        if buffer:
            store.save_position_evals(buffer)
            buffer.clear()
    finally:
        for p in procs:
            p.join(timeout=15)
            if p.is_alive():
                p.terminate()
                p.join(timeout=5)
        fen_q.close()
        res_q.close()

    if first_err is not None:
        raise RuntimeError(f"Stockfish position grading failed: {first_err}")

    return cached
