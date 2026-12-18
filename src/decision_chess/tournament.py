"""Milestone 3: Steps 2-3 adaptive full-game tournament runner & Fisher-info scheduler."""

from __future__ import annotations

import hashlib
import random
import threading
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path

from decision_chess.bots.base import BotAdapter
from decision_chess.bots.local import BotSpec, build_bot
from decision_chess.bots.openrouter import DecisionAPIError, DecisionModelBot, ModelSpec
from decision_chess.openings import Opening
from decision_chess.probes import ProbePosition, summarize_probes
from decision_chess.rating import SolveResult, solve_elo
from decision_chess.representations import PRIMARY_TRACK
from decision_chess.runner import MatchTask, make_game_id, play_game
from decision_chess.storage import (
    ActiveGameRecord,
    BenchmarkStore,
    GameRecord,
    PlyRecord,
    utc_now_iso,
)


@dataclass(frozen=True, slots=True)
class TournamentConfig:
    """Configuration for a merged Steps 2-3 adaptive full-game tournament."""

    track: str = PRIMARY_TRACK
    anchor_bot_id: str = "sf_anchor_1320"
    anchor_elo: float = 1320.0
    seed_pairs: int = 2  # paired openings per initial anchor (2 pairs = 4 games)
    peer_pairs: int = 2  # paired openings per model-vs-model peer matchup
    peer_radius: int = 2  # each model plays its nearest `peer_radius` decision peers
    refine_rounds: int = 6
    refine_pairs: int = 1  # paired openings per adaptive zoom-in matchup per round
    target_se: float = 50.0
    min_games_per_model: int = 12
    max_games_per_model: int = 40
    max_cost_usd: float = 2.0
    max_plies: int = 160
    concurrency: int = 4
    timeout_s: float = 30.0
    seed: int = 2026
    log_plies: bool = True


@dataclass(slots=True)
class TournamentRunReport:
    """Summary returned after running Steps 2-3 adaptive tournament."""

    games_played: int = 0
    games_failed: int = 0
    total_cost_usd: float = 0.0
    stopped_reason: str = "completed"
    errors: list[str] = field(default_factory=list)
    solve_result: SolveResult | None = None


def _pair_seed(base_seed: int, *parts: object) -> int:
    h = hashlib.blake2b(digest_size=8)
    h.update(str(base_seed).encode())
    for p in parts:
        h.update(b"|")
        h.update(str(p).encode())
    return int.from_bytes(h.digest(), "big")


def expected_score(elo_a: float, elo_b: float) -> float:
    """Bradley-Terry / Elo expected score for player A against player B."""
    return 1.0 / (1.0 + 10.0 ** ((elo_b - elo_a) / 400.0))


def fisher_info(elo_a: float, elo_b: float) -> float:
    """Per-game Fisher information p*(1-p); peaks at 0.25 when Elo_a == Elo_b."""
    p = expected_score(elo_a, elo_b)
    return p * (1.0 - p)


def estimate_initial_elos_from_probes(
    store: BenchmarkStore,
    probes: list[ProbePosition] | None,
    anchor_elos: dict[str, float],
    model_ids: list[str],
    track: str,
) -> dict[str, float]:
    """Estimate rough starting Elos for models by interpolating Step 1 Win% drops against anchors.

    Falls back to the median anchor Elo when Step 1 probe data is missing.
    """
    default_elo = sorted(anchor_elos.values())[len(anchor_elos) // 2] if anchor_elos else 700.0
    estimates = {mid: default_elo for mid in model_ids}
    if not probes:
        return estimates

    all_records = store.fetch_probes()
    if not all_records:
        return estimates

    summaries = summarize_probes(all_records, probes)

    # Local anchor probes are format-agnostic; take any track recorded for local anchors.
    anchor_points: list[tuple[float, float]] = []
    seen_anchors: set[str] = set()
    for s in summaries:
        if s.bot_id in anchor_elos and s.bot_id not in seen_anchors:
            seen_anchors.add(s.bot_id)
            anchor_points.append((s.mean_win_pct_drop, anchor_elos[s.bot_id]))

    if len(anchor_points) < 2:
        return estimates

    # Enforce monotonic envelope (higher Win% drop -> lower Elo) sorted by drop ascending.
    anchor_points.sort(key=lambda pair: pair[0])
    drops = [p[0] for p in anchor_points]
    elos = [p[1] for p in anchor_points]

    model_drops: dict[str, float] = {}
    for s in summaries:
        if s.bot_id in estimates and s.track == track:
            model_drops[s.bot_id] = s.mean_win_pct_drop

    for mid, drop in model_drops.items():
        if drop <= drops[0]:
            estimates[mid] = elos[0]
        elif drop >= drops[-1]:
            estimates[mid] = elos[-1]
        else:
            for i in range(len(drops) - 1):
                if drops[i] <= drop <= drops[i + 1]:
                    span = max(1e-9, drops[i + 1] - drops[i])
                    frac = (drop - drops[i]) / span
                    estimates[mid] = elos[i] + frac * (elos[i + 1] - elos[i])
                    break

    return estimates


def plan_color_paired_tasks(
    bot_a: str,
    bot_b: str,
    openings: list[Opening],
    *,
    pairs: int,
    stage: str,
    track: str,
    existing_keys: set[tuple[str, str, str]],
    seed: int,
    max_plies: int = 160,
    log_plies: bool = True,
) -> list[MatchTask]:
    """Schedule ``pairs`` fresh color-swapped openings between ``bot_a`` and ``bot_b``."""
    if bot_a == bot_b or pairs <= 0:
        return []

    a, b = sorted((bot_a, bot_b))
    rng = random.Random(_pair_seed(seed, "tournament_openings", stage, track, a, b))
    shuffled_openings = list(openings)
    rng.shuffle(shuffled_openings)

    tasks: list[MatchTask] = []
    chosen_pairs = 0
    for op in shuffled_openings:
        k1 = (op.opening_id, a, b)
        k2 = (op.opening_id, b, a)
        if k1 in existing_keys or k2 in existing_keys:
            continue
        for white_id, black_id in ((a, b), (b, a)):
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
            existing_keys.add((op.opening_id, white_id, black_id))
        chosen_pairs += 1
        if chosen_pairs >= pairs:
            break
    return tasks


def pick_adaptive_matchups(
    *,
    model_ids: list[str],
    anchor_ids: list[str],
    solve_result: SolveResult,
    target_se: float,
    min_games_per_model: int,
    max_games_per_model: int,
) -> list[tuple[str, str]]:
    """Select high-Fisher-information pairings for models needing tighter Elo CIs.

    If a model is undefeated (100% score) or winless (0% score) against all anchors
    played so far, force a bracketing match against a stronger/weaker anchor rather
    than letting an unanchored peer cluster float to extreme Elo.
    """
    by_id = {r.bot_id: r for r in solve_result.ratings}
    anchor_set = set(anchor_ids)
    sorted_anchors = sorted(
        [aid for aid in anchor_ids if aid in by_id], key=lambda a: by_id[a].elo
    )

    pair_counts: Counter[tuple[str, str]] = Counter()
    # Track each model's record specifically against local anchors for bracketing.
    anchor_stats: dict[str, list[float]] = {m: [0.0, 0.0] for m in model_ids}  # [score, games]
    highest_beaten_anchor: dict[str, float] = {}
    lowest_lost_anchor: dict[str, float] = {}

    for p in solve_result.pair_summaries:
        a, b = sorted((p.bot_a, p.bot_b))
        pair_counts[(a, b)] = p.games

        for m_id, opp_id, m_wins, draws, opp_wins in (
            (p.bot_a, p.bot_b, p.a_wins, p.draws, p.b_wins),
            (p.bot_b, p.bot_a, p.b_wins, p.draws, p.a_wins),
        ):
            if m_id in anchor_stats and opp_id in anchor_set:
                anchor_stats[m_id][0] += m_wins + 0.5 * draws
                anchor_stats[m_id][1] += p.games
                opp_elo = by_id[opp_id].elo
                if m_wins > 0:
                    highest_beaten_anchor[m_id] = max(
                        highest_beaten_anchor.get(m_id, -1e9), opp_elo
                    )
                if opp_wins > 0:
                    lowest_lost_anchor[m_id] = min(
                        lowest_lost_anchor.get(m_id, 1e9), opp_elo
                    )

    # Prioritize models with unbracketed anchor records, extreme scores, or widest SE.
    candidates: list[tuple[float, str, str | None]] = []
    for mid in model_ids:
        r = by_id.get(mid)
        if r is None or r.games >= max_games_per_model:
            continue

        a_score, a_games = anchor_stats[mid]
        unbounded_high = a_games > 0 and a_score >= a_games - 1e-9
        unbounded_low = a_games > 0 and a_score <= 1e-9
        forced_anchor: str | None = None

        if unbounded_high and sorted_anchors:
            hi = highest_beaten_anchor.get(mid, sorted_anchors[0] and by_id[sorted_anchors[0]].elo)
            higher = [aid for aid in sorted_anchors if by_id[aid].elo > hi + 20.0]
            if higher:
                # Jump ~2 rungs up (binary-search style) to bracket quickly.
                forced_anchor = higher[min(1, len(higher) - 1)]
        elif unbounded_low and sorted_anchors:
            lo = lowest_lost_anchor.get(mid, by_id[sorted_anchors[-1]].elo)
            lower = [aid for aid in sorted_anchors if by_id[aid].elo < lo - 20.0]
            if lower:
                forced_anchor = lower[max(0, len(lower) - 2)]

        extreme = unbounded_high or unbounded_low or r.score_pct <= 2.0 or r.score_pct >= 98.0
        needs_more = extreme or r.games < min_games_per_model or r.se > target_se
        if not needs_more:
            continue
        urgency = (
            (1000.0 if extreme else 0.0)
            + r.se
            + max(0, min_games_per_model - r.games) * 10.0
        )
        candidates.append((urgency, mid, forced_anchor))

    candidates.sort(reverse=True)
    pool = [bid for bid in [*anchor_ids, *model_ids] if bid in by_id]
    chosen_pairs: list[tuple[str, str]] = []
    scheduled_set: set[tuple[str, str]] = set()

    for _, mid, forced_anchor in candidates:
        if forced_anchor is not None:
            pair_key = tuple(sorted((mid, forced_anchor)))
            if pair_key not in scheduled_set:
                scheduled_set.add(pair_key)
                chosen_pairs.append((mid, forced_anchor))
                continue

        r_m = by_id[mid]
        best_opp: str | None = None
        best_score = -1.0
        for opp in pool:
            if opp == mid:
                continue
            key = tuple(sorted((mid, opp)))
            if key in scheduled_set:
                continue
            if opp in model_ids and by_id[opp].games >= max_games_per_model:
                continue

            info = fisher_info(r_m.elo, by_id[opp].elo)
            n_prev = pair_counts[key]
            peer_bonus = 1.15 if opp in model_ids else 1.0
            score = peer_bonus * info / (1.0 + 0.25 * n_prev)
            if score > best_score:
                best_score = score
                best_opp = opp

        if best_opp is not None:
            pair_key = tuple(sorted((mid, best_opp)))
            scheduled_set.add(pair_key)
            chosen_pairs.append((mid, best_opp))

    return chosen_pairs


class _ThreadLocalBotPool:
    """Manages per-thread warm BotAdapters and closes all of them cleanly on exit."""

    def __init__(
        self,
        local_specs: dict[str, BotSpec],
        model_specs: dict[str, ModelSpec],
        stockfish_path: str | Path,
        *,
        track: str,
        timeout_s: float,
        custom_bot_factory: Callable[[str], BotAdapter] | None = None,
    ) -> None:
        self._local_specs = local_specs
        self._model_specs = model_specs
        self._sf_path = Path(stockfish_path)
        self._track = track
        self._timeout_s = timeout_s
        self._custom_factory = custom_bot_factory
        self._tls = threading.local()
        self._lock = threading.Lock()
        self._all_bots: list[BotAdapter] = []

    def get(self, bot_id: str) -> BotAdapter:
        cache: dict[str, BotAdapter] | None = getattr(self._tls, "bots", None)
        if cache is None:
            cache = {}
            self._tls.bots = cache

        bot = cache.get(bot_id)
        if bot is not None:
            return bot

        if self._custom_factory is not None:
            bot = self._custom_factory(bot_id)
        elif bot_id in self._local_specs:
            bot = build_bot(self._local_specs[bot_id], self._sf_path)
        elif bot_id in self._model_specs:
            m = self._model_specs[bot_id]
            bot = DecisionModelBot(
                bot_id=m.bot_id,
                model_slug=m.slug,
                track=self._track,
                state_format=m.state_format,
                timeout_s=self._timeout_s,
            )
        else:
            raise KeyError(f"Unknown bot_id in tournament pool: {bot_id!r}")

        bot.open()
        cache[bot_id] = bot
        with self._lock:
            self._all_bots.append(bot)
        return bot

    def close_all(self) -> None:
        with self._lock:
            bots = list(self._all_bots)
            self._all_bots.clear()
        for bot in bots:
            try:
                bot.close()
            except OSError:
                pass


def run_concurrent_games(
    tasks: list[MatchTask],
    *,
    local_specs: list[BotSpec],
    model_specs: list[ModelSpec],
    stockfish_path: str | Path,
    store: BenchmarkStore,
    track: str = PRIMARY_TRACK,
    concurrency: int = 4,
    timeout_s: float = 30.0,
    budget_remaining_usd: float | None = None,
    custom_bot_factory: Callable[[str], BotAdapter] | None = None,
    on_game_complete: Callable[[GameRecord, float], None] | None = None,
) -> tuple[list[GameRecord], float, list[str]]:
    """Run ``tasks`` concurrently across threads, persisting each completed game to SQLite."""
    if not tasks:
        return [], 0.0, []

    pool = _ThreadLocalBotPool(
        local_specs={s.bot_id: s for s in local_specs},
        model_specs={m.bot_id: m for m in model_specs},
        stockfish_path=stockfish_path,
        track=track,
        timeout_s=timeout_s,
        custom_bot_factory=custom_bot_factory,
    )

    active_lock = threading.Lock()
    active_store = BenchmarkStore(store.db_path, check_same_thread=False)

    def _run_one(
        task: MatchTask,
    ) -> tuple[str, GameRecord | MatchTask, list[PlyRecord] | str]:
        gid = make_game_id(
            task.stage, task.track, task.opening_id, task.white_id, task.black_id
        )
        started_at = utc_now_iso()

        def _on_ply(
            game_id: str,
            board_obj: object,
            last_uci: str | None,
            last_san: str | None,
            ply_count: int,
        ) -> None:
            rec = ActiveGameRecord(
                game_id=game_id,
                stage=task.stage,
                track=task.track,
                white_id=task.white_id,
                black_id=task.black_id,
                opening_id=task.opening_id,
                start_fen=task.start_fen,
                current_fen=board_obj.fen(),  # type: ignore[attr-defined]
                last_move_uci=last_uci,
                last_move_san=last_san,
                ply_count=ply_count,
                started_at=started_at,
                updated_at=utc_now_iso(),
            )
            with active_lock:
                active_store.upsert_active_game(rec)

        try:
            white = pool.get(task.white_id)
            black = pool.get(task.black_id)
            rec, plies = play_game(white, black, task, on_ply=_on_ply)
            return ("ok", rec, plies)
        except DecisionAPIError as exc:
            return ("err", task, str(exc))
        finally:
            with active_lock:
                active_store.delete_active_game(gid)

    completed: list[GameRecord] = []
    errors: list[str] = []
    spent = 0.0

    try:
        with ThreadPoolExecutor(max_workers=max(1, min(concurrency, len(tasks)))) as executor:
            futures = [executor.submit(_run_one, task) for task in tasks]
            for fut in as_completed(futures):
                status, payload, extra = fut.result()
                if status == "err":
                    failed_task = payload
                    assert isinstance(failed_task, MatchTask)
                    errors.append(
                        f"{failed_task.white_id} vs {failed_task.black_id} "
                        f"({failed_task.opening_id}): {extra}"
                    )
                    continue

                rec = payload
                assert isinstance(rec, GameRecord)
                plies = extra if isinstance(extra, list) else []
                game_cost = sum(p.cost_usd for p in plies)
                spent += game_cost
                store.save_game(rec, plies if plies else None)
                completed.append(rec)
                if on_game_complete:
                    on_game_complete(rec, game_cost)

                if budget_remaining_usd is not None and spent >= budget_remaining_usd:
                    for pending in futures:
                        pending.cancel()
                    break
    finally:
        pool.close_all()
        active_store.close()

    return completed, spent, errors


def _solve_joint_tournament(
    store: BenchmarkStore,
    *,
    track: str,
    anchor_bot_id: str,
    anchor_elo: float,
    n_bootstrap: int,
    seed: int,
) -> SolveResult:
    step0_games = store.fetch_games(stages=["step0_anchor"], track="local")
    tourn_games = store.fetch_games(stages=["step2_initial", "step3_refine"], track=track)
    return solve_elo(
        [*step0_games, *tourn_games],
        fixed_ratings={anchor_bot_id: anchor_elo},
        n_bootstrap=n_bootstrap,
        seed=seed,
    )


def run_adaptive_tournament(
    *,
    local_specs: list[BotSpec],
    model_specs: list[ModelSpec],
    openings: list[Opening],
    stockfish_path: str | Path,
    store: BenchmarkStore,
    config: TournamentConfig,
    probes: list[ProbePosition] | None = None,
    custom_bot_factory: Callable[[str], BotAdapter] | None = None,
    on_phase: Callable[[str], None] | None = None,
    on_game_complete: Callable[[GameRecord, float], None] | None = None,
) -> TournamentRunReport:
    """Execute merged Steps 2-3 adaptive tournament against calibrated Step 0 anchors."""
    report = TournamentRunReport()
    model_ids = [m.bot_id for m in model_specs]
    anchor_ids = [s.bot_id for s in local_specs]

    # Step 0 anchor ratings establish the reference ladder for initial seeding.
    step0_games = store.fetch_games(stages=["step0_anchor"], track="local")
    if not step0_games:
        raise RuntimeError(
            "No Step 0 anchor games found in SQLite. Run `dchess step0-calibrate` first."
        )
    step0_solved = solve_elo(
        step0_games,
        fixed_ratings={config.anchor_bot_id: config.anchor_elo},
        n_bootstrap=0,
    )
    anchor_elos = {r.bot_id: r.elo for r in step0_solved.ratings if r.bot_id in set(anchor_ids)}
    existing_keys = store.existing_track_game_keys(config.track)

    def _run_batch(tasks: list[MatchTask], label: str) -> bool:
        """Run a task batch respecting remaining budget; returns False if budget hit."""
        if not tasks:
            return True
        remaining = max(0.0, config.max_cost_usd - report.total_cost_usd)
        if remaining <= 0.0 and config.max_cost_usd > 0.0:
            report.stopped_reason = "budget_reached"
            return False
        if on_phase:
            on_phase(f"{label} ({len(tasks)} games)")
        done, spent, errs = run_concurrent_games(
            tasks,
            local_specs=local_specs,
            model_specs=model_specs,
            stockfish_path=stockfish_path,
            store=store,
            track=config.track,
            concurrency=config.concurrency,
            timeout_s=config.timeout_s,
            budget_remaining_usd=remaining,
            custom_bot_factory=custom_bot_factory,
            on_game_complete=on_game_complete,
        )
        report.games_played += len(done)
        report.games_failed += len(errs)
        report.total_cost_usd += spent
        report.errors.extend(errs)
        if report.total_cost_usd >= config.max_cost_usd:
            report.stopped_reason = "budget_reached"
            return False
        return True

    # --- Phase 2a: Seeding each model against its 2 nearest estimated local anchors ---
    init_elos = estimate_initial_elos_from_probes(
        store, probes, anchor_elos, model_ids, config.track
    )
    existing_tourn_games = store.fetch_games(
        stages=["step2_initial", "step3_refine"], track=config.track
    )
    played_counts = Counter[str]()
    for g in existing_tourn_games:
        played_counts[g.white_id] += 1
        played_counts[g.black_id] += 1

    seed_tasks: list[MatchTask] = []
    for mid in model_ids:
        if played_counts[mid] >= config.seed_pairs * 4:
            continue
        est = init_elos[mid]
        nearest_anchors = sorted(anchor_elos.keys(), key=lambda aid: abs(anchor_elos[aid] - est))[:2]
        for aid in nearest_anchors:
            seed_tasks.extend(
                plan_color_paired_tasks(
                    mid,
                    aid,
                    openings,
                    pairs=config.seed_pairs,
                    stage="step2_initial",
                    track=config.track,
                    existing_keys=existing_keys,
                    seed=config.seed,
                    max_plies=config.max_plies,
                    log_plies=config.log_plies,
                )
            )
    if not _run_batch(seed_tasks, "Step 2a: Anchor seeding"):
        report.solve_result = _solve_joint_tournament(
            store,
            track=config.track,
            anchor_bot_id=config.anchor_bot_id,
            anchor_elo=config.anchor_elo,
            n_bootstrap=200,
            seed=config.seed,
        )
        return report

    # --- Phase 2b: Initial model-vs-model peer matchups ---
    if len(model_ids) >= 2 and config.peer_pairs > 0:
        mid_solve = _solve_joint_tournament(
            store,
            track=config.track,
            anchor_bot_id=config.anchor_bot_id,
            anchor_elo=config.anchor_elo,
            n_bootstrap=0,
            seed=config.seed,
        )
        elo_lookup = {r.bot_id: r.elo for r in mid_solve.ratings}
        ordered_models = sorted(model_ids, key=lambda m: elo_lookup.get(m, init_elos[m]))
        peer_tasks: list[MatchTask] = []
        for i, m_a in enumerate(ordered_models):
            for j in range(i + 1, min(len(ordered_models), i + config.peer_radius + 1)):
                m_b = ordered_models[j]
                peer_tasks.extend(
                    plan_color_paired_tasks(
                        m_a,
                        m_b,
                        openings,
                        pairs=config.peer_pairs,
                        stage="step2_initial",
                        track=config.track,
                        existing_keys=existing_keys,
                        seed=config.seed,
                        max_plies=config.max_plies,
                        log_plies=config.log_plies,
                    )
                )
        if not _run_batch(peer_tasks, "Step 2b: Model-vs-model peer round-robin"):
            report.solve_result = _solve_joint_tournament(
                store,
                track=config.track,
                anchor_bot_id=config.anchor_bot_id,
                anchor_elo=config.anchor_elo,
                n_bootstrap=200,
                seed=config.seed,
            )
            return report

    # --- Phase 3: Adaptive Fisher-information zoom-in loop ---
    for r_idx in range(1, config.refine_rounds + 1):
        cur_solve = _solve_joint_tournament(
            store,
            track=config.track,
            anchor_bot_id=config.anchor_bot_id,
            anchor_elo=config.anchor_elo,
            n_bootstrap=100,
            seed=config.seed + r_idx,
        )
        matchups = pick_adaptive_matchups(
            model_ids=model_ids,
            anchor_ids=anchor_ids,
            solve_result=cur_solve,
            target_se=config.target_se,
            min_games_per_model=config.min_games_per_model,
            max_games_per_model=config.max_games_per_model,
        )
        if not matchups:
            report.stopped_reason = "target_se_reached"
            break

        refine_tasks: list[MatchTask] = []
        for bot_a, bot_b in matchups:
            refine_tasks.extend(
                plan_color_paired_tasks(
                    bot_a,
                    bot_b,
                    openings,
                    pairs=config.refine_pairs,
                    stage="step3_refine",
                    track=config.track,
                    existing_keys=existing_keys,
                    seed=config.seed + r_idx * 1000,
                    max_plies=config.max_plies,
                    log_plies=config.log_plies,
                )
            )
        if not refine_tasks:
            report.stopped_reason = "openings_exhausted"
            break

        if not _run_batch(refine_tasks, f"Step 3 (round {r_idx}/{config.refine_rounds}): Adaptive zoom-in"):
            break

    report.solve_result = _solve_joint_tournament(
        store,
        track=config.track,
        anchor_bot_id=config.anchor_bot_id,
        anchor_elo=config.anchor_elo,
        n_bootstrap=400,
        seed=config.seed,
    )
    return report
