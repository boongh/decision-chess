"""Anchored Bradley-Terry Elo solver, bootstrap 95% CIs, diagnostics, and PGN export."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from decision_chess.storage import GameRecord

LN10_OVER_400 = math.log(10.0) / 400.0


@dataclass(frozen=True, slots=True)
class PlayerRating:
    """Solved Elo rating and summary statistics for one player."""

    bot_id: str
    elo: float
    ci_low: float
    ci_high: float
    se: float
    games: int
    wins: int
    draws: int
    losses: int
    score_pct: float
    draw_pct: float
    is_fixed: bool


@dataclass(frozen=True, slots=True)
class PairSummary:
    """Head-to-head summary between two bots (bot_a vs bot_b)."""

    bot_a: str
    bot_b: str
    games: int
    a_wins: int
    draws: int
    b_wins: int
    a_score_pct: float


@dataclass(frozen=True, slots=True)
class SolveResult:
    """Output of an anchored Bradley-Terry Elo solve."""

    ratings: list[PlayerRating]
    white_advantage_elo: float
    total_games: int
    pair_summaries: list[PairSummary]
    warnings: list[str] = field(default_factory=list)


def _result_to_white_score(result: str) -> float:
    if result == "1-0":
        return 1.0
    if result == "0-1":
        return 0.0
    if result == "1/2-1/2":
        return 0.5
    raise ValueError(f"Unsupported chess result: {result!r}")


def _fit_bt_mle(
    w_idx: np.ndarray,
    b_idx: np.ndarray,
    scores: np.ndarray,
    n_players: int,
    fixed_map: dict[int, float],
    *,
    fit_white_adv: bool = True,
    reg_strength: float = 1e-5,
    x0: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """Fit Bradley-Terry logistic MLE on Elo scale with fixed anchor(s)."""
    free_indices = [i for i in range(n_players) if i not in fixed_map]
    free_pos = {idx: pos for pos, idx in enumerate(free_indices)}
    n_free = len(free_indices)
    anchor_mean = float(np.mean(list(fixed_map.values()))) if fixed_map else 1320.0

    n_params = n_free + (1 if fit_white_adv else 0)
    if x0 is None:
        init = np.zeros(n_params, dtype=np.float64)
        init[:n_free] = anchor_mean
    else:
        init = x0.copy()

    # Pre-index free parameter lookups for fast vectorized gradient computation.
    w_free_mask = np.array([i in free_pos for i in w_idx], dtype=bool)
    b_free_mask = np.array([i in free_pos for i in b_idx], dtype=bool)
    w_free_col = np.array([free_pos.get(i, 0) for i in w_idx], dtype=np.int64)
    b_free_col = np.array([free_pos.get(i, 0) for i in b_idx], dtype=np.int64)

    def unpack(theta: np.ndarray) -> tuple[np.ndarray, float]:
        r = np.empty(n_players, dtype=np.float64)
        for idx, val in fixed_map.items():
            r[idx] = val
        if n_free:
            r[free_indices] = theta[:n_free]
        w_adv = float(theta[n_free]) if fit_white_adv else 0.0
        return r, w_adv

    def nll_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        r, w_adv = unpack(theta)
        diff = r[w_idx] - r[b_idx] + w_adv
        z = LN10_OVER_400 * diff
        # Numerically stable log(1 + exp(z)) and sigmoid(z)
        log1p_exp_z = np.logaddexp(0.0, z)
        nll = float(np.sum(log1p_exp_z - scores * z))

        p = 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))
        err = (p - scores) * LN10_OVER_400

        grad = np.zeros(n_params, dtype=np.float64)
        if n_free:
            np.add.at(grad, w_free_col[w_free_mask], err[w_free_mask])
            np.add.at(grad, b_free_col[b_free_mask], -err[b_free_mask])

            # Tiny L2 regularization in normalized Elo units prevents +/-inf blowup
            # if a player currently has 0% or 100% score.
            scaled = (theta[:n_free] - anchor_mean) / 400.0
            nll += 0.5 * reg_strength * float(np.sum(scaled * scaled))
            grad[:n_free] += reg_strength * scaled / 400.0

        if fit_white_adv:
            grad[n_free] = float(np.sum(err))
            nll += 0.5 * reg_strength * ((w_adv / 400.0) ** 2)
            grad[n_free] += reg_strength * (w_adv / 400.0) / 400.0

        return nll, grad

    if n_params == 0:
        return unpack(init)

    res = minimize(
        nll_and_grad,
        init,
        method="L-BFGS-B",
        jac=True,
        options={"ftol": 1e-12, "gtol": 1e-9, "maxiter": 500},
    )
    return unpack(res.x)


def _check_connectivity(
    n_players: int,
    w_idx: np.ndarray,
    b_idx: np.ndarray,
    player_names: list[str],
    fixed_indices: set[int],
) -> list[str]:
    adj: dict[int, set[int]] = defaultdict(set)
    for w, b in zip(w_idx, b_idx, strict=True):
        adj[int(w)].add(int(b))
        adj[int(b)].add(int(w))

    visited: set[int] = set()
    stack = list(fixed_indices)
    while stack:
        cur = stack.pop()
        if cur in visited:
            continue
        visited.add(cur)
        for nxt in adj[cur]:
            if nxt not in visited:
                stack.append(nxt)

    disconnected = [player_names[i] for i in range(n_players) if i not in visited]
    if disconnected:
        return [
            "Disconnected players (no path to fixed anchor): " + ", ".join(disconnected)
        ]
    return []


def solve_elo(
    games: Iterable[GameRecord],
    fixed_ratings: dict[str, float],
    *,
    fit_white_adv: bool = True,
    n_bootstrap: int = 400,
    seed: int = 42,
    reg_strength: float = 1e-5,
) -> SolveResult:
    """Solve Elo ratings via anchored Bradley-Terry MLE with paired-block bootstrap 95% CIs.

    Pass a single entry in ``fixed_ratings`` (e.g., ``{"sf_anchor_1320": 1320.0}``) for a
    Joint Global Solve, or pass all calibrated Step 0 anchors for a Frozen-Anchor Solve.
    """
    game_list = list(games)
    if not game_list:
        raise ValueError("Cannot solve Elo with zero games")

    player_set: set[str] = set()
    for g in game_list:
        player_set.add(g.white_id)
        player_set.add(g.black_id)

    missing_anchors = [bid for bid in fixed_ratings if bid not in player_set]
    if missing_anchors:
        raise ValueError(
            f"Fixed anchor(s) not present in games: {', '.join(missing_anchors)}"
        )

    player_names = sorted(player_set)
    name_to_idx = {name: idx for idx, name in enumerate(player_names)}
    fixed_map = {name_to_idx[name]: float(elo) for name, elo in fixed_ratings.items()}

    w_idx = np.array([name_to_idx[g.white_id] for g in game_list], dtype=np.int64)
    b_idx = np.array([name_to_idx[g.black_id] for g in game_list], dtype=np.int64)
    scores = np.array([_result_to_white_score(g.result) for g in game_list], dtype=np.float64)

    point_ratings, white_adv = _fit_bt_mle(
        w_idx,
        b_idx,
        scores,
        len(player_names),
        fixed_map,
        fit_white_adv=fit_white_adv,
        reg_strength=reg_strength,
    )

    # Group games into color-paired blocks (opening_id + unordered player pair) so
    # bootstrap resampling preserves the color-swap design.
    blocks_map: dict[tuple[str, str, str], list[int]] = defaultdict(list)
    for idx, g in enumerate(game_list):
        a, b = sorted((g.white_id, g.black_id))
        blocks_map[(g.opening_id, a, b)].append(idx)
    blocks = list(blocks_map.values())

    rng = np.random.default_rng(seed)
    free_indices = [i for i in range(len(player_names)) if i not in fixed_map]
    warm_x0 = np.concatenate(
        [
            point_ratings[free_indices],
            np.array([white_adv], dtype=np.float64) if fit_white_adv else np.array([]),
        ]
    )

    boot_samples = np.empty((max(n_bootstrap, 1), len(player_names)), dtype=np.float64)
    if n_bootstrap > 0:
        n_blocks = len(blocks)
        for b_iter in range(n_bootstrap):
            sampled_blocks = rng.integers(0, n_blocks, size=n_blocks)
            sample_idx = [i for blk_i in sampled_blocks for i in blocks[int(blk_i)]]
            s_arr = np.array(sample_idx, dtype=np.int64)
            r_boot, _ = _fit_bt_mle(
                w_idx[s_arr],
                b_idx[s_arr],
                scores[s_arr],
                len(player_names),
                fixed_map,
                fit_white_adv=fit_white_adv,
                reg_strength=reg_strength,
                x0=warm_x0,
            )
            boot_samples[b_iter] = r_boot
    else:
        boot_samples[0] = point_ratings

    # Aggregate per-player W/D/L and pairwise overlap diagnostics.
    wdl: dict[str, list[int]] = {name: [0, 0, 0] for name in player_names}
    pair_wdl: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0, 0])
    for g in game_list:
        s = _result_to_white_score(g.result)
        if s == 1.0:
            wdl[g.white_id][0] += 1
            wdl[g.black_id][2] += 1
        elif s == 0.0:
            wdl[g.white_id][2] += 1
            wdl[g.black_id][0] += 1
        else:
            wdl[g.white_id][1] += 1
            wdl[g.black_id][1] += 1

        a, b = sorted((g.white_id, g.black_id))
        if g.white_id == a:
            if s == 1.0:
                pair_wdl[(a, b)][0] += 1
            elif s == 0.0:
                pair_wdl[(a, b)][2] += 1
            else:
                pair_wdl[(a, b)][1] += 1
        else:
            if s == 1.0:
                pair_wdl[(a, b)][2] += 1
            elif s == 0.0:
                pair_wdl[(a, b)][0] += 1
            else:
                pair_wdl[(a, b)][1] += 1

    warnings = _check_connectivity(
        len(player_names), w_idx, b_idx, player_names, set(fixed_map.keys())
    )

    ratings: list[PlayerRating] = []
    for idx, name in enumerate(player_names):
        w, d, l = wdl[name]
        n = w + d + l
        score_pct = 100.0 * (w + 0.5 * d) / n if n else 0.0
        draw_pct = 100.0 * d / n if n else 0.0
        is_fixed = idx in fixed_map
        if is_fixed or n_bootstrap <= 0:
            ci_low = ci_high = float(point_ratings[idx])
            se = 0.0
        else:
            col = boot_samples[:, idx]
            ci_low = float(np.percentile(col, 2.5))
            ci_high = float(np.percentile(col, 97.5))
            se = float(np.std(col, ddof=1))

        if score_pct == 0.0 or score_pct == 100.0:
            warnings.append(
                f"Extreme score for {name} ({score_pct:.1f}% over {n} games): "
                "add closer-rated opponents for a well-identified Elo."
            )

        ratings.append(
            PlayerRating(
                bot_id=name,
                elo=float(point_ratings[idx]),
                ci_low=ci_low,
                ci_high=ci_high,
                se=se,
                games=n,
                wins=w,
                draws=d,
                losses=l,
                score_pct=score_pct,
                draw_pct=draw_pct,
                is_fixed=is_fixed,
            )
        )

    ratings.sort(key=lambda r: r.elo, reverse=True)
    elo_map = {r.bot_id: r.elo for r in ratings}

    pair_summaries: list[PairSummary] = []
    for (a, b), (aw, dr, bw) in pair_wdl.items():
        # Order each pair with stronger bot first for easier reading.
        if elo_map[b] > elo_map[a]:
            a, b, aw, bw = b, a, bw, aw
        n = aw + dr + bw
        a_score = 100.0 * (aw + 0.5 * dr) / n if n else 0.0
        pair_summaries.append(
            PairSummary(
                bot_a=a,
                bot_b=b,
                games=n,
                a_wins=aw,
                draws=dr,
                b_wins=bw,
                a_score_pct=a_score,
            )
        )
    pair_summaries.sort(key=lambda p: (elo_map[p.bot_a], elo_map[p.bot_b]), reverse=True)

    return SolveResult(
        ratings=ratings,
        white_advantage_elo=white_adv,
        total_games=len(game_list),
        pair_summaries=pair_summaries,
        warnings=warnings,
    )


def export_pgn(games: Iterable[GameRecord], out_path: str | Path) -> int:
    """Export stored games to a standard multi-game PGN file (Ordo/BayesElo compatible)."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as fh:
        for g in games:
            fh.write(g.pgn.strip())
            fh.write("\n\n")
            count += 1
    return count
