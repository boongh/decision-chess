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

from decision_chess.bots.local import load_bot_specs
from decision_chess.openings import generate_balanced_openings, load_openings, save_openings
from decision_chess.rating import SolveResult, export_pgn, solve_elo
from decision_chess.runner import plan_banded_ladder_tasks, run_match_tasks
from decision_chess.storage import BenchmarkStore

DEFAULT_STOCKFISH = Path(".bin/stockfish")
DEFAULT_CONFIG = Path("configs/step0_bots.yaml")
DEFAULT_OPENINGS = Path("data/openings_8ply.jsonl")
DEFAULT_DB = Path("runs/benchmark.db")

console = Console()


def _render_solve_result(res: SolveResult) -> None:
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

    for r in res.ratings:
        ci_str = "ANCHOR" if r.is_fixed else f"[{r.ci_low:.0f}, {r.ci_high:.0f}]"
        se_str = "-" if r.is_fixed else f"±{r.se:.1f}"
        table.add_row(
            r.bot_id,
            f"{r.elo:.1f}",
            ci_str,
            se_str,
            str(r.games),
            f"{r.wins}/{r.draws}/{r.losses}",
            f"{r.score_pct:.1f}%",
            f"{r.draw_pct:.1f}%",
        )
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
        games = store.fetch_games(stages=stages, track=args.track)
    res = solve_elo(games, fixed_ratings=fixed, n_bootstrap=args.bootstrap, seed=args.seed)
    _render_solve_result(res)
    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(asdict(res), indent=2), encoding="utf-8")
        console.print(f"[green]Wrote JSON report to {out_path}[/]")


def _cmd_export_pgn(args: argparse.Namespace) -> None:
    stages = args.stages.split(",") if args.stages else None
    with BenchmarkStore(args.db) as store:
        games = store.fetch_games(stages=stages, track=args.track)
    n = export_pgn(games, args.out)
    console.print(f"[green]Exported {n} games to {args.out}[/]")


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
    p_solve.add_argument("--track", type=str, default=None, help="Track filter (e.g. local).")
    p_solve.add_argument("--bootstrap", type=int, default=400)
    p_solve.add_argument("--seed", type=int, default=42)
    p_solve.add_argument("--json-out", type=Path, default=None)
    p_solve.set_defaults(func=_cmd_solve)

    p_pgn = sub.add_parser("export-pgn", help="Export SQLite games to Ordo/BayesElo PGN.")
    p_pgn.add_argument("--db", type=Path, default=DEFAULT_DB)
    p_pgn.add_argument("--out", type=Path, required=True)
    p_pgn.add_argument("--stages", type=str, default=None)
    p_pgn.add_argument("--track", type=str, default=None)
    p_pgn.set_defaults(func=_cmd_export_pgn)

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
