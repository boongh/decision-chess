"""Command-line interface (`dchess`) for decision-chess Step 0 calibration & Elo solving."""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict
from pathlib import Path

from rich.console import Console
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.table import Table

from decision_chess.bots.base import BotAdapter
from decision_chess.bots.local import build_bot, load_bot_specs
from decision_chess.bots.openrouter import (
    DecisionAPIError,
    DecisionModelBot,
    load_model_specs,
)
from decision_chess.calibration import (
    BotCalibrationSummary,
    TurnSample,
    evaluate_calibration,
    grade_positions_parallel,
)
from decision_chess.dashboard import DashboardDataProvider, create_dashboard_server
from decision_chess.export_site import export_static_site
from decision_chess.openings import generate_balanced_openings, load_openings, save_openings
from decision_chess.probes import (
    ProbeBotSummary,
    generate_probe_suite,
    load_probes,
    run_probe_suite,
    save_probes,
    summarize_probes,
)
from decision_chess.rating import SolveResult, export_pgn, solve_elo
from decision_chess.representations import PRIMARY_TRACK
from decision_chess.runner import plan_banded_ladder_tasks, run_match_tasks
from decision_chess.storage import BenchmarkStore, GameRecord
from decision_chess.tournament import TournamentConfig, run_adaptive_tournament

DEFAULT_STOCKFISH = Path(".bin/stockfish")
DEFAULT_CONFIG = Path("configs/step0_bots.yaml")
DEFAULT_MODELS_CONFIG = Path("configs/models.yaml")
DEFAULT_OPENINGS = Path("data/openings_8ply.jsonl")
DEFAULT_PROBES = Path("data/step1_probes.jsonl")
DEFAULT_DB = Path("runs/benchmark.db")

console = Console()


def _render_solve_result(
    res: SolveResult,
    *,
    telemetry: dict[str, dict[str, float]] | None = None,
    highlight_bots: set[str] | None = None,
) -> None:
    show_tel = bool(telemetry)
    table = Table(
        title=f"Anchored Elo Ratings ({res.total_games} games | White adv: {res.white_advantage_elo:+.1f} Elo)"
    )
    table.add_column("Bot ID", style="bold", no_wrap=True)
    table.add_column("Elo", justify="right", style="cyan", no_wrap=True)
    table.add_column("95% CI", justify="right", no_wrap=True)
    table.add_column("SE", justify="right", no_wrap=True)
    table.add_column("Games", justify="right", no_wrap=True)
    table.add_column("W / D / L", justify="right", no_wrap=True)
    table.add_column("Score%", justify="right", no_wrap=True)
    table.add_column("Draw%", justify="right", no_wrap=True)
    if show_tel:
        table.add_column("Avg ms", justify="right", no_wrap=True)
        table.add_column("Cost ($)", justify="right", no_wrap=True)

    for r in res.ratings:
        ci_str = "ANCHOR" if r.is_fixed else f"[{r.ci_low:.0f}, {r.ci_high:.0f}]"
        se_str = "-" if r.is_fixed else f"±{r.se:.1f}"
        row_style = "bold green" if highlight_bots and r.bot_id in highlight_bots else ""
        cells = [
            r.bot_id,
            f"{r.elo:.1f}",
            ci_str,
            se_str,
            str(r.games),
            f"{r.wins}/{r.draws}/{r.losses}",
            f"{r.score_pct:.1f}%",
            f"{r.draw_pct:.1f}%",
        ]
        if show_tel:
            t = (telemetry or {}).get(r.bot_id)
            cells.append(f"{t['avg_latency_ms']:.0f}" if t else "-")
            cells.append(f"${t['total_cost_usd']:.4f}" if t else "-")
        table.add_row(*cells, style=row_style)
    console.print(table)

    pair_table = Table(title="Pairwise Overlap Summary (Stronger vs. Weaker)")
    pair_table.add_column("Stronger Bot")
    pair_table.add_column("Weaker Bot")
    pair_table.add_column("Games", justify="right")
    pair_table.add_column("W / D / L", justify="right")
    pair_table.add_column("Stronger Score%", justify="right")

    for p in res.pair_summaries:
        style = "yellow" if p.a_score_pct >= 92.0 or p.a_score_pct <= 8.0 else ""
        pair_table.add_row(
            p.bot_a,
            p.bot_b,
            str(p.games),
            f"{p.a_wins}/{p.draws}/{p.b_wins}",
            f"{p.a_score_pct:.1f}%",
            style=style,
        )
    console.print(pair_table)

    for w in res.warnings:
        console.print(f"[bold yellow]Warning:[/] {w}")


def _cmd_generate_openings(args: argparse.Namespace) -> None:
    console.print(
        f"Generating {args.count} balanced {args.plies}-ply openings "
        f"(|eval| <= {args.max_abs_cp} cp, seed={args.seed})..."
    )
    openings = generate_balanced_openings(
        stockfish_path=args.stockfish,
        count=args.count,
        plies=args.plies,
        max_abs_cp=args.max_abs_cp,
        seed=args.seed,
    )
    save_openings(openings, args.out)
    console.print(f"[green]Saved {len(openings)} openings to {args.out}[/]")


def _cmd_step0_calibrate(args: argparse.Namespace) -> None:
    specs, anchor_id = load_bot_specs(args.config)
    anchor_spec = next(s for s in specs if s.bot_id == anchor_id)
    anchor_elo = anchor_spec.anchor_elo if anchor_spec.anchor_elo is not None else 1320.0

    openings_path = Path(args.openings)
    if not openings_path.exists():
        raise FileNotFoundError(
            f"Opening book not found at {openings_path}. Run `dchess generate-openings` first."
        )
    openings = load_openings(openings_path)

    with BenchmarkStore(args.db) as store:
        existing = store.existing_game_keys(stage="step0_anchor", track="local")
        tasks = plan_banded_ladder_tasks(
            bot_ids=[s.bot_id for s in specs],
            openings=openings,
            neighbor_radius=args.radius,
            pairs_per_matchup=args.pairs,
            stage="step0_anchor",
            track="local",
            max_plies=args.max_plies,
            log_plies=args.log_plies,
            seed=args.seed,
            existing_keys=existing,
        )

        console.print(
            f"Step 0 banded ladder: {len(specs)} bots, radius={args.radius}, "
            f"{args.pairs} paired openings/matchup -> "
            f"{len(tasks)} new games to run ({len(existing)} already in DB)."
        )

        if tasks:
            with Progress(
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                MofNCompleteColumn(),
                TimeElapsedColumn(),
                TimeRemainingColumn(),
                console=console,
            ) as progress:
                prog_id = progress.add_task("Running Step 0 games", total=len(tasks))
                run_match_tasks(
                    tasks,
                    specs=specs,
                    stockfish_path=args.stockfish,
                    store=store,
                    workers=args.workers,
                    on_game_complete=lambda _rec: progress.advance(prog_id),
                )

        games = store.fetch_games(stages=["step0_anchor"], track="local")

    res = solve_elo(
        games,
        fixed_ratings={anchor_id: anchor_elo},
        n_bootstrap=args.bootstrap,
        seed=args.seed,
    )
    _render_solve_result(res)


def _parse_anchors(raw_anchors: list[str]) -> dict[str, float]:
    out: dict[str, float] = {}
    for item in raw_anchors:
        if "=" not in item:
            raise ValueError(f"Expected BOT_ID=ELO format for --anchor, got {item!r}")
        bot_id, val = item.split("=", 1)
        out[bot_id.strip()] = float(val.strip())
    return out


def _cmd_solve(args: argparse.Namespace) -> None:
    fixed = _parse_anchors(args.anchor)
    stages = args.stages.split(",") if args.stages else None
    with BenchmarkStore(args.db) as store:
        if args.freeze_step0:
            step0_games = store.fetch_games(stages=["step0_anchor"], track="local")
            if not step0_games:
                raise RuntimeError("Cannot use --freeze-step0 without step0_anchor games.")
            step0_res = solve_elo(step0_games, fixed_ratings=fixed, n_bootstrap=0)
            tourn_stages = stages or ["step2_initial", "step3_refine"]
            games = store.fetch_games(stages=tourn_stages, track=args.track)
            played_ids = {g.white_id for g in games} | {g.black_id for g in games}
            fixed = {r.bot_id: r.elo for r in step0_res.ratings if r.bot_id in played_ids}
        elif args.joint_track:
            step0_games = store.fetch_games(stages=["step0_anchor"], track="local")
            tourn_stages = stages or ["step2_initial", "step3_refine"]
            tourn_games = store.fetch_games(stages=tourn_stages, track=args.joint_track)
            games = [*step0_games, *tourn_games]
        else:
            games = store.fetch_games(stages=stages, track=args.track)

        telemetry = store.ply_telemetry_by_bot(track=args.joint_track or args.track)

    res = solve_elo(games, fixed_ratings=fixed, n_bootstrap=args.bootstrap, seed=args.seed)
    _render_solve_result(res, telemetry=telemetry or None)
    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(asdict(res), indent=2), encoding="utf-8")
        console.print(f"[green]Wrote JSON report to {out_path}[/]")


def _cmd_tournament(args: argparse.Namespace) -> None:
    local_specs, anchor_id = load_bot_specs(args.local_config)
    anchor_spec = next(s for s in local_specs if s.bot_id == anchor_id)
    anchor_elo = anchor_spec.anchor_elo if anchor_spec.anchor_elo is not None else 1320.0

    selected_ids = (
        [m.strip() for m in args.models.split(",") if m.strip()] if args.models else None
    )
    model_specs = load_model_specs(
        args.models_config,
        free_only=args.free_only,
        bot_ids=selected_ids,
    )
    if not model_specs:
        raise ValueError("No decision models matched the selection filters.")

    openings = load_openings(args.openings)
    probes = load_probes(args.probes) if Path(args.probes).exists() else None

    cfg = TournamentConfig(
        track=args.track,
        anchor_bot_id=anchor_id,
        anchor_elo=anchor_elo,
        seed_pairs=args.seed_pairs,
        peer_pairs=args.peer_pairs,
        peer_radius=args.peer_radius,
        refine_rounds=args.refine_rounds,
        refine_pairs=args.refine_pairs,
        target_se=args.target_se,
        min_games_per_model=args.min_games,
        max_games_per_model=args.max_games,
        max_cost_usd=args.max_cost_usd,
        max_plies=args.max_plies,
        concurrency=args.concurrency,
        timeout_s=args.timeout,
        seed=args.seed,
        log_plies=True,
    )

    console.print(
        f"Starting Steps 2-3 tournament: {len(model_specs)} model(s) vs "
        f"{len(local_specs)} anchors [track={cfg.track}, max_cost=${cfg.max_cost_usd:.2f}]"
    )

    def _on_phase(msg: str) -> None:
        console.print(f"[bold cyan]>> {msg}[/]")

    def _on_game(rec: GameRecord, cost: float) -> None:
        console.print(
            f"   {rec.white_id} vs {rec.black_id} ({rec.opening_id}) -> "
            f"{rec.result} [{rec.termination_reason}, {rec.ply_count} plies, ${cost:.4f}]",
            markup=False,
            emoji=False,
        )

    with BenchmarkStore(args.db) as store:
        report = run_adaptive_tournament(
            local_specs=local_specs,
            model_specs=model_specs,
            openings=openings,
            stockfish_path=args.stockfish,
            store=store,
            config=cfg,
            probes=probes,
            on_phase=_on_phase,
            on_game_complete=_on_game,
        )
        telemetry = store.ply_telemetry_by_bot(track=cfg.track)

    console.print(
        f"\n[bold]Tournament finished[/] ({report.stopped_reason}): "
        f"{report.games_played} played, {report.games_failed} failed, "
        f"session spend=${report.total_cost_usd:.4f}"
    )
    if report.errors:
        for err in report.errors[:5]:
            console.print(f"  [yellow]Error:[/] {err}", markup=False, emoji=False)

    if report.solve_result is not None:
        _render_solve_result(
            report.solve_result,
            telemetry=telemetry,
            highlight_bots={m.bot_id for m in model_specs},
        )
        if args.json_out:
            out_path = Path(args.json_out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(
                json.dumps(
                    {
                        "stopped_reason": report.stopped_reason,
                        "games_played": report.games_played,
                        "games_failed": report.games_failed,
                        "session_cost_usd": report.total_cost_usd,
                        "telemetry": telemetry,
                        "solve": asdict(report.solve_result),
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            console.print(f"[green]Wrote tournament JSON report to {out_path}[/]")


def _render_probe_summary(summaries: list[ProbeBotSummary]) -> None:
    table = Table(title="Step 1 Single-Move Probe Summary (Lower Win% Drop = Stronger)")
    table.add_column("Bot ID", style="bold", no_wrap=True)
    table.add_column("Track", no_wrap=True)
    table.add_column("Trials", justify="right", no_wrap=True)
    table.add_column("Mean Win% Drop", justify="right", style="cyan", no_wrap=True)
    table.add_column("Med Drop", justify="right", no_wrap=True)
    table.add_column("Top-1%", justify="right", no_wrap=True)
    table.add_column("Top-3%", justify="right", no_wrap=True)
    table.add_column("Order Flip%", justify="right", no_wrap=True)
    table.add_column("Avg ms", justify="right", no_wrap=True)
    table.add_column("Cost ($)", justify="right", no_wrap=True)

    for s in summaries:
        flip_str = "-" if s.order_flip_rate is None else f"{s.order_flip_rate:.1f}%"
        table.add_row(
            s.bot_id,
            s.track,
            str(s.trials),
            f"{s.mean_win_pct_drop:.2f}%",
            f"{s.median_win_pct_drop:.2f}%",
            f"{s.top1_pct:.1f}%",
            f"{s.top3_pct:.1f}%",
            flip_str,
            f"{s.mean_latency_ms:.0f}",
            f"${s.total_cost_usd:.4f}",
        )
    console.print(table)


def _cmd_generate_probes(args: argparse.Namespace) -> None:
    openings = load_openings(args.openings)
    console.print(
        f"Generating {args.count} Step 1 probe positions "
        f"(Stockfish depth={args.depth}, seed={args.seed})..."
    )
    probes = generate_probe_suite(
        stockfish_path=args.stockfish,
        openings=openings,
        count=args.count,
        eval_depth=args.depth,
        seed=args.seed,
    )
    save_probes(probes, args.out)
    console.print(f"[green]Saved {len(probes)} probe positions to {args.out}[/]")


def _cmd_step1_probe(args: argparse.Namespace) -> None:
    probes_path = Path(args.probes)
    if not probes_path.exists():
        raise FileNotFoundError(
            f"Probe suite not found at {probes_path}. Run `dchess generate-probes` first."
        )
    probes = load_probes(probes_path)
    if args.limit_positions is not None:
        probes = probes[: args.limit_positions]

    shuffle_seeds = tuple(int(s.strip()) for s in args.shuffles.split(",") if s.strip())
    bots: list[BotAdapter] = []

    if args.include_local_anchors:
        local_specs, _ = load_bot_specs(args.local_config)
        for spec in local_specs:
            bots.append(build_bot(spec, args.stockfish))

    if not args.local_only:
        selected_ids = (
            [m.strip() for m in args.models.split(",") if m.strip()] if args.models else None
        )
        model_specs = load_model_specs(
            args.models_config,
            free_only=args.free_only,
            bot_ids=selected_ids,
        )
        for m in model_specs:
            bots.append(
                DecisionModelBot(
                    bot_id=m.bot_id,
                    model_slug=m.slug,
                    track=args.track,
                    state_format=m.state_format,
                    timeout_s=args.timeout,
                )
            )

    if not bots:
        raise ValueError("No bots selected for Step 1 probing.")

    console.print(
        f"Step 1 probes: {len(bots)} bot(s) x {len(probes)} position(s) x "
        f"{len(shuffle_seeds)} shuffle(s) [track={args.track}]"
    )

    errors: list[tuple[str, str]] = []
    with BenchmarkStore(args.db) as store:
        for bot in bots:
            console.print(f"  -> Running [bold]{bot.bot_id}[/] ...")
            try:
                run_probe_suite(
                    [bot],
                    probes,
                    store,
                    track=args.track,
                    shuffle_seeds=shuffle_seeds,
                )
            except DecisionAPIError as exc:
                errors.append((bot.bot_id, str(exc)))
                console.print(
                    f"     API error ({bot.bot_id}): {exc}",
                    style="bold red",
                    markup=False,
                    emoji=False,
                )

        records = store.fetch_probes(track=args.track, bot_ids=[b.bot_id for b in bots])

    if records:
        _render_probe_summary(summarize_probes(records, probes))
    if errors:
        console.print(f"[bold yellow]{len(errors)} model(s) encountered API errors.[/]")


def _cmd_probe_report(args: argparse.Namespace) -> None:
    probes = load_probes(args.probes)
    with BenchmarkStore(args.db) as store:
        records = store.fetch_probes(track=args.track)
    if not records:
        console.print("[yellow]No Step 1 probe records found.[/]")
        return
    summaries = summarize_probes(records, probes)
    _render_probe_summary(summaries)
    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps([asdict(s) for s in summaries], indent=2),
            encoding="utf-8",
        )
        console.print(f"[green]Wrote probe JSON report to {out_path}[/]")


def _cmd_export_pgn(args: argparse.Namespace) -> None:
    stages = args.stages.split(",") if args.stages else None
    with BenchmarkStore(args.db) as store:
        games = store.fetch_games(stages=stages, track=args.track)
    n = export_pgn(games, args.out)
    console.print(f"[green]Exported {n} games to {args.out}[/]")


def _cmd_export_site(args: argparse.Namespace) -> None:
    summary = export_static_site(
        db_path=args.db,
        out_dir=args.out,
        track=args.track,
        include_step0_games=args.include_step0_games,
        freeze_step0=args.freeze_step0,
        clean=args.clean,
        models_config=args.models_config,
        local_config=args.local_config,
        probes_path=args.probes,
    )
    kb = summary.total_bytes / 1024.0
    console.print(
        f"[green]Exported static site data to {summary.out_dir}[/]: "
        f"{summary.models_count} models, {summary.anchors_count} anchors, "
        f"{summary.games_exported} games (.json + .pgn), "
        f"{summary.probe_rows_exported} probe rows ({kb:.1f} KB total)"
    )


def _render_calibration_summary(
    summaries: list[BotCalibrationSummary], title: str
) -> None:
    table = Table(title=title)
    table.add_column("Bot ID", style="bold", no_wrap=True)
    table.add_column("Track", no_wrap=True)
    table.add_column("Turns", justify="right", no_wrap=True)
    table.add_column("Spearman", justify="right", no_wrap=True)
    table.add_column("NDCG@5", justify="right", style="cyan", no_wrap=True)
    table.add_column("P(Good)", justify="right", no_wrap=True)
    table.add_column("P(Blund)", justify="right", no_wrap=True)
    table.add_column("NLL#1", justify="right", no_wrap=True)
    table.add_column("ECE(G)", justify="right", no_wrap=True)
    table.add_column("Conf", justify="right", no_wrap=True)
    table.add_column("GoodAcc", justify="right", no_wrap=True)
    table.add_column("Overconf", justify="right", no_wrap=True)
    table.add_column("Ent", justify="right", no_wrap=True)

    for s in summaries:
        table.add_row(
            s.bot_id,
            s.track,
            str(s.turns),
            f"{s.spearman_rho:+.3f}",
            f"{s.ndcg_at_5:.3f}",
            f"{s.p_good:.1f}%",
            f"{s.p_blunder:.1f}%",
            f"{s.nll_best:.2f}",
            f"{s.ece_top_good:.1f}%",
            f"{s.mean_top_conf:.1f}%",
            f"{s.good_move_acc:.1f}%",
            f"{s.overconf_gap_good:+.1f}%",
            f"{s.norm_entropy:.2f}",
        )
    console.print(table)


def _cmd_calibration_report(args: argparse.Namespace) -> None:
    samples: list[TurnSample] = []
    with BenchmarkStore(args.db) as store:
        if args.source == "probes":
            probes = load_probes(args.probes)
            probe_map = {p.position_id: p for p in probes}
            records = store.fetch_probes(track=args.track)
            for r in records:
                if args.exclude_local_anchors and (
                    r.bot_id.startswith("sf_") or r.bot_id == "uniform_random"
                ):
                    continue
                if not r.probs:
                    continue
                p = probe_map.get(r.position_id)
                if p is None:
                    continue
                samples.append(
                    TurnSample(
                        bot_id=r.bot_id,
                        track=r.track,
                        chosen_uci=r.chosen_uci,
                        probs=r.probs,
                        move_win_pcts=p.move_win_pcts,
                    )
                )
            title = f"Step 1 Probe Calibration vs Stockfish Depth-12 ({args.track or 'all tracks'})"
        else:
            track = args.track or PRIMARY_TRACK
            plies = store.fetch_model_plies(
                track=track,
                exclude_local_anchors=args.exclude_local_anchors,
            )
            fens = [p.fen_before for p in plies]
            unique_fens = list(dict.fromkeys(fens))
            cached = store.fetch_position_evals(depth=args.depth, fens=unique_fens)
            missing = sum(1 for f in unique_fens if f not in cached)
            if missing > 0:
                console.print(
                    f"Grading {missing} uncached tournament positions at Stockfish "
                    f"depth={args.depth} MultiPV=all ({args.workers} workers)..."
                )
                with Progress(
                    TextColumn("[progress.description]{task.description}"),
                    BarColumn(),
                    MofNCompleteColumn(),
                    TimeElapsedColumn(),
                    TimeRemainingColumn(),
                    console=console,
                ) as progress:
                    prog_id = progress.add_task(
                        f"Grading depth={args.depth} FENs", total=missing
                    )
                    evals = grade_positions_parallel(
                        unique_fens,
                        stockfish_path=args.stockfish,
                        store=store,
                        depth=args.depth,
                        workers=args.workers,
                        on_progress=lambda n: progress.advance(prog_id, n),
                    )
            else:
                evals = cached

            for ply in plies:
                ev = evals.get(ply.fen_before)
                if ev is None or not ply.probs:
                    continue
                samples.append(
                    TurnSample(
                        bot_id=ply.bot_id,
                        track=track,
                        chosen_uci=ply.chosen_uci,
                        probs=ply.probs,
                        move_win_pcts=ev.move_win_pcts,
                        ply_index=ply.ply_index,
                    )
                )
            title = (
                f"Tournament Ply Calibration vs Stockfish Depth-{args.depth} "
                f"({track}, {len(samples)} turns)"
            )

    if not samples:
        console.print("[yellow]No evaluated turns with probability distributions found.[/]")
        return

    summaries = evaluate_calibration(samples)
    _render_calibration_summary(summaries, title=title)
    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps([asdict(s) for s in summaries], indent=2),
            encoding="utf-8",
        )
        console.print(f"[green]Wrote calibration JSON report to {out_path}[/]")


def _cmd_dashboard(args: argparse.Namespace) -> None:
    provider = DashboardDataProvider(
        db_path=args.db,
        models_config=args.models_config,
        local_config=args.local_config,
        probes_path=args.probes,
    )
    server = create_dashboard_server(provider, host=args.host, port=args.port)
    url = f"http://{args.host}:{args.port}/"
    console.print(f"[bold green]decision-chess live dashboard[/] running at [bold cyan]{url}[/]")
    console.print(f"Watching SQLite DB: {args.db} (press Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        console.print("\nShutting down dashboard...")
    finally:
        server.server_close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dchess",
        description="Zero-shot System 1 decision model chess Elo benchmark harness.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_open = sub.add_parser("generate-openings", help="Generate Stockfish-verified 8-ply openings.")
    p_open.add_argument("--stockfish", type=Path, default=DEFAULT_STOCKFISH)
    p_open.add_argument("--out", type=Path, default=DEFAULT_OPENINGS)
    p_open.add_argument("--count", type=int, default=120)
    p_open.add_argument("--plies", type=int, default=8)
    p_open.add_argument("--max-abs-cp", type=int, default=50)
    p_open.add_argument("--seed", type=int, default=42)
    p_open.set_defaults(func=_cmd_generate_openings)

    p_s0 = sub.add_parser("step0-calibrate", help="Run Step 0 local anchor & ladder calibration.")
    p_s0.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p_s0.add_argument("--openings", type=Path, default=DEFAULT_OPENINGS)
    p_s0.add_argument("--stockfish", type=Path, default=DEFAULT_STOCKFISH)
    p_s0.add_argument("--db", type=Path, default=DEFAULT_DB)
    p_s0.add_argument("--radius", type=int, default=2, help="Banded ladder neighbor radius.")
    p_s0.add_argument(
        "--pairs",
        type=int,
        default=50,
        help="Color-paired openings per adjacent matchup (2 * pairs games).",
    )
    p_s0.add_argument(
        "--workers",
        type=int,
        default=max(1, min(8, (os.cpu_count() or 2) - 2)),
        help="Parallel worker processes.",
    )
    p_s0.add_argument("--max-plies", type=int, default=200)
    p_s0.add_argument("--log-plies", action="store_true")
    p_s0.add_argument("--bootstrap", type=int, default=400)
    p_s0.add_argument("--seed", type=int, default=2026)
    p_s0.set_defaults(func=_cmd_step0_calibrate)

    p_solve = sub.add_parser("solve", help="Solve anchored Elo ratings from SQLite DB.")
    p_solve.add_argument("--db", type=Path, default=DEFAULT_DB)
    p_solve.add_argument(
        "--anchor",
        action="append",
        default=["sf_anchor_1320=1320"],
        help="Fixed anchor rating in BOT_ID=ELO format (repeatable).",
    )
    p_solve.add_argument("--stages", type=str, default=None, help="Comma-separated stages filter.")
    p_solve.add_argument("--track", type=str, default=None, help="Track filter (e.g. local or ascii_san_v1).")
    p_solve.add_argument(
        "--joint-track",
        type=str,
        default=None,
        help="Joint Global Solve: combine step0_anchor (local) + Steps 2-3 games for this track.",
    )
    p_solve.add_argument(
        "--freeze-step0",
        action="store_true",
        help="Frozen-Anchor Solve: fix all calibrated Step 0 anchor ratings when scoring models.",
    )
    p_solve.add_argument("--bootstrap", type=int, default=400)
    p_solve.add_argument("--seed", type=int, default=42)
    p_solve.add_argument("--json-out", type=Path, default=None)
    p_solve.set_defaults(func=_cmd_solve)

    p_tourn = sub.add_parser("tournament", help="Run Steps 2-3 adaptive full-game Elo tournament.")
    p_tourn.add_argument("--models-config", type=Path, default=DEFAULT_MODELS_CONFIG)
    p_tourn.add_argument("--local-config", type=Path, default=DEFAULT_CONFIG)
    p_tourn.add_argument("--openings", type=Path, default=DEFAULT_OPENINGS)
    p_tourn.add_argument("--probes", type=Path, default=DEFAULT_PROBES)
    p_tourn.add_argument("--stockfish", type=Path, default=DEFAULT_STOCKFISH)
    p_tourn.add_argument("--db", type=Path, default=DEFAULT_DB)
    p_tourn.add_argument("--track", type=str, default=PRIMARY_TRACK, choices=["ascii_san_v1", "fen_uci_v1"])
    p_tourn.add_argument("--free-only", action="store_true", help="Only run models marked free: true.")
    p_tourn.add_argument("--models", type=str, default=None, help="Comma-separated model bot_ids.")
    p_tourn.add_argument("--seed-pairs", type=int, default=2, help="Paired openings per initial anchor.")
    p_tourn.add_argument("--peer-pairs", type=int, default=2, help="Paired openings per peer matchup.")
    p_tourn.add_argument("--peer-radius", type=int, default=2, help="Nearest peers played in Step 2b.")
    p_tourn.add_argument("--refine-rounds", type=int, default=6, help="Adaptive zoom-in rounds (Step 3).")
    p_tourn.add_argument("--refine-pairs", type=int, default=1, help="Paired openings per round in Step 3.")
    p_tourn.add_argument("--target-se", type=float, default=50.0, help="Stop refining a model once SE <= this.")
    p_tourn.add_argument("--min-games", type=int, default=12)
    p_tourn.add_argument("--max-games", type=int, default=40)
    p_tourn.add_argument("--max-cost-usd", type=float, default=2.0, help="Session USD budget guard.")
    p_tourn.add_argument("--max-plies", type=int, default=160)
    p_tourn.add_argument("--concurrency", type=int, default=4)
    p_tourn.add_argument("--timeout", type=float, default=30.0)
    p_tourn.add_argument("--seed", type=int, default=2026)
    p_tourn.add_argument("--json-out", type=Path, default=None)
    p_tourn.set_defaults(func=_cmd_tournament)

    p_pgn = sub.add_parser("export-pgn", help="Export SQLite games to Ordo/BayesElo PGN.")
    p_pgn.add_argument("--db", type=Path, default=DEFAULT_DB)
    p_pgn.add_argument("--out", type=Path, required=True)
    p_pgn.add_argument("--stages", type=str, default=None)
    p_pgn.add_argument("--track", type=str, default=None)
    p_pgn.set_defaults(func=_cmd_export_pgn)

    p_site = sub.add_parser(
        "export-site",
        help="Dump static JSON/PGN assets for Astro / Cloudflare Workers Static Assets.",
    )
    p_site.add_argument("--db", type=Path, default=DEFAULT_DB)
    p_site.add_argument("--out", type=Path, default=Path("web/public"))
    p_site.add_argument("--track", type=str, default=PRIMARY_TRACK, choices=["ascii_san_v1", "fen_uci_v1"])
    p_site.add_argument("--models-config", type=Path, default=DEFAULT_MODELS_CONFIG)
    p_site.add_argument("--local-config", type=Path, default=DEFAULT_CONFIG)
    p_site.add_argument("--probes", type=Path, default=DEFAULT_PROBES)
    p_site.add_argument(
        "--include-step0-games",
        action="store_true",
        help="Also export per-game JSON/PGN files for all Step 0 local anchor games.",
    )
    p_site.add_argument("--freeze-step0", action="store_true")
    p_site.add_argument(
        "--clean",
        action="store_true",
        help="Remove existing files in <out>/games/ before exporting.",
    )
    p_site.set_defaults(func=_cmd_export_site)

    p_gp = sub.add_parser("generate-probes", help="Generate Stockfish-graded Step 1 probe positions.")
    p_gp.add_argument("--stockfish", type=Path, default=DEFAULT_STOCKFISH)
    p_gp.add_argument("--openings", type=Path, default=DEFAULT_OPENINGS)
    p_gp.add_argument("--out", type=Path, default=DEFAULT_PROBES)
    p_gp.add_argument("--count", type=int, default=30)
    p_gp.add_argument("--depth", type=int, default=12)
    p_gp.add_argument("--seed", type=int, default=42)
    p_gp.set_defaults(func=_cmd_generate_probes)

    p_s1 = sub.add_parser("step1-probe", help="Run Step 1 single-move probes on decision models / anchors.")
    p_s1.add_argument("--models-config", type=Path, default=DEFAULT_MODELS_CONFIG)
    p_s1.add_argument("--local-config", type=Path, default=DEFAULT_CONFIG)
    p_s1.add_argument("--stockfish", type=Path, default=DEFAULT_STOCKFISH)
    p_s1.add_argument("--probes", type=Path, default=DEFAULT_PROBES)
    p_s1.add_argument("--db", type=Path, default=DEFAULT_DB)
    p_s1.add_argument("--track", type=str, default="ascii_san_v1", choices=["ascii_san_v1", "fen_uci_v1"])
    p_s1.add_argument("--free-only", action="store_true", help="Only run models marked free: true.")
    p_s1.add_argument("--models", type=str, default=None, help="Comma-separated model bot_ids.")
    p_s1.add_argument("--include-local-anchors", action="store_true", help="Also probe local Step 0 anchors.")
    p_s1.add_argument("--local-only", action="store_true", help="Only run local Step 0 anchors (no API calls).")
    p_s1.add_argument("--limit-positions", type=int, default=None, help="Run only first N probe positions.")
    p_s1.add_argument("--shuffles", type=str, default="101,202", help="Comma-separated shuffle seeds.")
    p_s1.add_argument("--timeout", type=float, default=30.0)
    p_s1.set_defaults(func=_cmd_step1_probe)

    p_pr = sub.add_parser("probe-report", help="Render Step 1 probe summary from SQLite.")
    p_pr.add_argument("--db", type=Path, default=DEFAULT_DB)
    p_pr.add_argument("--probes", type=Path, default=DEFAULT_PROBES)
    p_pr.add_argument("--track", type=str, default=None)
    p_pr.add_argument("--json-out", type=Path, default=None)
    p_pr.set_defaults(func=_cmd_probe_report)

    p_cal = sub.add_parser(
        "calibration-report",
        help="Analyze rank alignment and probability calibration against Stockfish MultiPV.",
    )
    p_cal.add_argument("--source", choices=["probes", "plies"], default="probes")
    p_cal.add_argument("--db", type=Path, default=DEFAULT_DB)
    p_cal.add_argument("--probes", type=Path, default=DEFAULT_PROBES)
    p_cal.add_argument("--stockfish", type=Path, default=DEFAULT_STOCKFISH)
    p_cal.add_argument("--track", type=str, default=None)
    p_cal.add_argument("--depth", type=int, default=10, help="Stockfish depth for ply grading.")
    p_cal.add_argument(
        "--workers",
        type=int,
        default=max(1, min(8, (os.cpu_count() or 2) - 2)),
    )
    p_cal.add_argument("--include-local-anchors", dest="exclude_local_anchors", action="store_false")
    p_cal.set_defaults(exclude_local_anchors=True)
    p_cal.add_argument("--json-out", type=Path, default=None)
    p_cal.set_defaults(func=_cmd_calibration_report)

    p_dash = sub.add_parser("dashboard", help="Serve the live local benchmark web dashboard.")
    p_dash.add_argument("--db", type=Path, default=DEFAULT_DB)
    p_dash.add_argument("--models-config", type=Path, default=DEFAULT_MODELS_CONFIG)
    p_dash.add_argument("--local-config", type=Path, default=DEFAULT_CONFIG)
    p_dash.add_argument("--probes", type=Path, default=DEFAULT_PROBES)
    p_dash.add_argument("--host", type=str, default="127.0.0.1")
    p_dash.add_argument("--port", type=int, default=5678)
    p_dash.set_defaults(func=_cmd_dashboard)

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
