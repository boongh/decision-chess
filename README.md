<div align="center">

<img src="web/public/favicon.png" width="76" alt="DecisionChess logo" />

# DecisionChess

**Zero-shot chess Elo ratings and game replays for System 1 decision models.**

[![Live Leaderboard](https://img.shields.io/badge/Live%20Leaderboard-decision--chess.suvijakv.dev-c4567e?style=for-the-badge)](https://decision-chess.suvijakv.dev/)
[![GitHub Repo](https://img.shields.io/badge/GitHub-boongh%2Fdecision--chess-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/boongh/decision-chess)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776ab?style=for-the-badge&logo=python&logoColor=white)](pyproject.toml)
[![Stockfish 19](<https://img.shields.io/badge/Anchor-Stockfish%2019%20(1320)-2d2629?style=for-the-badge>)](configs/step0_bots.yaml)
[![License: MIT](https://img.shields.io/badge/License-MIT-786a70?style=for-the-badge)](LICENSE)

[**Live Leaderboard & Game Replays →**](https://decision-chess.suvijakv.dev/) · [**Source Repository →**](https://github.com/boongh/decision-chess)

</div>

---

## Purpose

**System 1 decision models** (such as Gemini Decision, Liquid `d1`, Drex Max, Mammoth, Perplexity Decider, Microsoft Decision, Nemotron Decision, Clef, and Jev) are purpose-built to evaluate a shared `state` against typed questions (`choice`, `noul`, `score`) and return **calibrated probabilities in a single forward pass with zero output tokens** — no chain-of-thought, no token-by-token text generation.

Chess is a uniquely clean zero-shot stress test for this model class:

- **Zero illegal moves by construction:** No reachable chess position has more than 218 legal moves (middlegames average ~33), fitting comfortably inside OpenRouter's 256-option `choice` head. Every turn is a single structured `choice` request over the exact legal moves.
- **Pure intuition without search or reasoning tokens:** Models must read board geometry, spot hanging pieces, and evaluate tactics in one forward pass.
- **Grounded Elo scale across the full spectrum:** Because many zero-shot models lose almost every game to Stockfish's lowest native `UCI_Elo` setting (`1320`), `DecisionChess` calibrates a continuous 12-rung local bot ladder extending from **uniform random (~-152 Elo)** all the way up to **1807 Elo**, pinned to a **single fixed anchor (`Stockfish 19 UCI_Elo = 1320`)**.

---

## Results

All tournament results below are on our primary **`ascii_san_v1`** track (2D labeled ASCII board + Standard Algebraic Notation, zero prose move hints), solved jointly across **2,338 total games** (`2,100` Step 0 local calibration games + `238` full tournament games) for a total OpenRouter spend of **\$0.34** (\$0.04 Step 1 probes + \$0.30 tournament).

<div align="center">
  <img src="docs/assets/elo-leaderboard.svg" alt="Zero-shot chess Elo leaderboard of System 1 decision models" width="100%" />
</div>

### Full Elo Leaderboard (`ascii_san_v1`, Joint Global Solve)

|    Rank | Model                                                                         |   Joint Elo |        95% CI | Games |        W / D / L | Step 1 Win% Drop | Order Flip% | Avg ms | Tourney Cost |
| ------: | ----------------------------------------------------------------------------- | ----------: | ------------: | ----: | ---------------: | ---------------: | ----------: | -----: | -----------: |
|       — | _`sf_anchor_1320` (Pinned Anchor)_                                            |  **1320.0** |      _ANCHOR_ | _402_ | _166 / 15 / 221_ |          _4.15%_ |         _—_ |   _51_ |   _\$0.0000_ |
|   **1** | **Gemini Decision 2** (`google/gemini-decision-2`)                            |  **1209.8** |  [1017, 1374] |    24 |       12 / 8 / 4 |        **5.19%** |    **0.0%** |    542 |     \$0.0382 |
|   **2** | **Gemini Decision 1** (`google/gemini-decision-1`)                            |  **1209.4** |  [1082, 1370] |    24 |       12 / 7 / 5 |        **6.94%** |    **0.0%** |    626 |     \$0.0419 |
|   **3** | **Liquid d1.3-ultra** (`liquid/d1.3-ultra`)                                   |  **1106.5** |   [890, 1303] |    24 |       12 / 5 / 7 |           13.36% |       20.0% |    705 | **\$0.0083** |
| **4\*** | **Nemotron 3.5 Decision 8B** (`nvidia/nemotron-3.5-decision-8b:free`)         | **833.9\*** |   [579, 2777] |   6\* |        4 / 2 / 0 |           11.90% |       13.3% |    740 | **\$0.0000** |
|   **5** | **Drex Max** (`nace-ai/drex-max`)                                             |   **741.0** |    [501, 983] |    24 |        9 / 7 / 8 |           11.08% |       30.0% |    673 |     \$0.0249 |
|   **6** | **Mammoth 1** (`baseten/mammoth-1`)                                           |   **724.2** |    [547, 950] |    24 |       11 / 8 / 5 |           12.40% |       13.3% |    688 |     \$0.0390 |
|   **7** | **Perplexity Decider v1.3** (`perplexity/pplx-decider-v1.3:free`)             |   **723.8** |   [426, 2651] |    22 |       15 / 6 / 1 |           11.10% |       16.7% |    606 | **\$0.0000** |
|   **8** | **Drex Max v2** (`nace-ai/drex-max-v2`)                                       |   **579.4** |    [371, 807] |    24 |       8 / 12 / 4 |           11.48% |       16.7% |    774 |     \$0.0246 |
|   **9** | **Perplexity Decider Flash v1.3** (`perplexity/pplx-decider-flash-v1.3:free`) |   **550.0** |    [175, 964] |    18 |       11 / 5 / 2 |           17.94% |       26.7% |    640 | **\$0.0000** |
|  **10** | **Microsoft Decision 1.1** (`microsoft/microsoft-decision-1.1`)               |   **501.7** |    [305, 695] |    24 |       9 / 13 / 2 |           17.03% |    **0.0%** |    654 |     \$0.0122 |
|  **11** | **Clef Flash** (`cloudflare/clef-flash`)                                      |   **345.3** |    [134, 551] |    24 |       4 / 19 / 1 |           17.46% |    **0.0%** |    704 |     \$0.0283 |
|  **12** | **Liquid d1.3** (`liquid/d1.3`)                                               |   **307.7** |    [113, 492] |    24 |       9 / 13 / 2 |           21.56% |       16.7% |    764 | **\$0.0057** |
|  **13** | **Jev 1.16** (`typesafe/jev-1.16`)                                            |   **170.9** |      [3, 321] |    24 |       6 / 15 / 3 |           26.16% |       16.7% |    569 |     \$0.0183 |
|  **14** | **GPT-6 Luna Decisions** (`openai/gpt-6-luna-decisions`)                      |   **166.7** |      [3, 314] |    26 |       5 / 17 / 4 |           24.43% |       60.0% |    508 |     \$0.0548 |
|  **15** | **LingDT Decision Fast** (`antdigital/lingdt-decision-fast-1.0:free`)         |   **-83.4** |   [-343, 144] |    18 |       1 / 7 / 10 |           28.10% |       40.0% |   1199 | **\$0.0000** |
|       — | _`uniform_random` (Local Floor)_                                              |    _-152.2_ | _[-280, -60]_ | _216_ |   _2 / 89 / 125_ |         _21.41%_ |         _—_ |    _0_ |   _\$0.0000_ |

> **Notes on excluded / provisional models:**
>
> - **Nemotron 3.5 Decision 8B (`:free`)** hit OpenRouter's 1,000/day free-tier request cap after 6 undefeated games (`4W/2D/0L`), making its 834 Elo provisional; **Perplexity Decider v1.3 (`:free`)** has a wide upper bound because it only lost 1 of 22 games.
> - **Clef 2 (`cloudflare/clef-2`)** was evaluated in Step 1 (`15.67%` Win% drop, `0.0%` flip rate, 37% of Step 1 spend at \$0.0148/60 calls) and excluded from full tournament play on cost/performance.
> - **Sage 2 (`levanto/sage2`)** returned `{'type': 'refusal'}` on chess positions; **Raven 1 (`langchain/raven-1:free`)** enforces a hard 16-option maximum on `choice` questions (`HTTP 422`).

### Key Findings

1. **Zero-shot System 1 models reach ~1,100–1,210 Elo with zero thinking tokens:** `Gemini Decision 2` (1210), `Gemini Decision 1` (1209), and `Liquid d1.3-ultra` (1107) formed a clear top tier within ~110–210 Elo of Stockfish 1320. `Liquid d1.3-ultra` played all **24 full games for \$0.0083** (~0.035 cents per game) and drew a 4-game match 2–2 against `Gemini Decision 1`.
2. **Exact `0.0%` permutation invariance separates architectures:** Five models (`Gemini Decision 2`, `Gemini Decision 1`, `Clef 2`, `Clef Flash`, and `Microsoft Decision 1.1`) picked the **exact same move on 30 out of 30 boards** when the ~35 legal options were completely reshuffled. Conversely, `GPT-6 Luna Decisions` flipped its move **60.0%** of the time and finished near the bottom (167 Elo).
3. **Board representation matters hugely without chain-of-thought:** Switching from raw `FEN + UCI` (`fen_uci_v1`) to a 2D labeled ASCII board + SAN (`ascii_san_v1`) cut Win% drop by **4–6 percentage points** across chess-capable models (and halved `Gemini Decision 2`'s drop from `10.4% → 5.4%` in our 10-board cross-tier ablation) while slashing option-order flip rates.
4. **Even negative Elo is real:** Because Elo is a relative log-odds scale anchored at 1320, `uniform_random` sits around **-152 Elo** — and `LingDT Decision Fast` finished at **-83 Elo** after losing a 118-ply checkmate to `uniform_random`.

<div align="center">
  <img src="docs/assets/step1-probes.svg" alt="Step 1 single-move probe accuracy and order-flip stability across 16 models" width="100%" />
</div>

<br />

<div align="center">
  <img src="docs/assets/track-a-vs-b.svg" alt="Board representation ablation: FEN+UCI vs ASCII+SAN" width="88%" />
</div>

---

## Methodology

### 4-Stage Benchmark Pipeline

### 1. Single-Anchor Rank-Skew Bot Ladder (Step 0)

```mermaid
flowchart LR
    S0["Step 0: Local Anchor Calibration\n12 bots · 2,100 games · $0\nPinned: Stockfish 19 UCI_Elo=1320"]
    S1["Step 1: Single-Move Probe Suite\n30 middlegame boards × 2 shuffles\nLichess Win% drop + order-flip bias"]
    S2["Step 2: Seeding & Peer Round-Robin\nColor-swapped 8-ply balanced openings\nNearest anchors + peer matchups"]
    S3["Step 3: Adaptive Zoom-In\nFisher-info p(1-p) matchmaking\nAuto-bracketing undefeated/winless runs"]
    SOLVE["Anchored Bradley-Terry MLE\nPaired-block bootstrap 95% CIs\nSQLite + Ordo/BayesElo PGN + Web"]

    S0 --> S1
    S0 --> S2
    S1 -. "Initial Elo estimate\nfor seeding" .-> S2
    S2 --> S3
    S3 -. "Re-solve Elo\neach round" .-> S3
    S3 --> SOLVE
```

### 1. Single-Anchor Rank-Skew Bot Ladder (Step 0)

Rather than assuming arbitrary Elo ratings for weak bots, only **one** bot is pinned: `sf_anchor_1320` (`Stockfish 19`, `UCI_LimitStrength = true`, `UCI_Elo = 1320`, `Threads = 1`, `Hash = 16 MB`, `movetime = 50 ms`).

To build a smooth ladder from uniform random up to ~1800 Elo, `RankSkewBot` ranks **all** $k$ legal moves with full-strength Stockfish `depth = 5` (`MultiPV = k`) and samples rank $r \in \{1, \dots, k\}$ from an exponential decay distribution:

$$P(r \mid \beta) = \frac{e^{-\beta (r - 1)}}{\sum_{j=1}^{k} e^{-\beta (j - 1)}}$$

- $\beta = 0$ is exact **uniform random** (`uniform_random`).
- Increasing $\beta \in \{0.05, 0.10, 0.17, 0.25, 0.36, 0.50, 0.65, 0.85, 1.20, 1.80\}$ smoothly concentrates probability mass toward Stockfish's top moves.
- All 12 local bots play a **banded ladder** (each bot plays only its 2 nearest neighbors above and below — 50 unique 8-ply balanced openings × 2 colors = 100 games per pair, **2,100 games** total), yielding healthy 50%–89% overlap across every adjacent rung with zero 100–0 blowouts (`sf_anchor_1320` vs `sf_skew_b0.65` finished 49.5%).

### 2. Zero-Shot Move Selection Protocol (Single Pass)

```mermaid
flowchart LR
    B["python-chess Board\n+ Legal Moves"]
    SHUF["Deterministic Shuffle\nseeded by (game_id, ply)"]
    FMT["Track Formatter (ascii_san_v1)\n2D ASCII board + SAN labels\nZero prose hints"]
    API["POST /api/v1/decisions\n1 choice question (<=218 options)\noutput_tokens = 0"]
    DB[("SQLite Store\ngames · plies · step1_probes\nMoves, probs, latency, cost")]

    B --> SHUF --> FMT --> API --> DB
```

- **Option-order de-biasing:** Legal moves are deterministically shuffled in the runner per `(game_id, ply)` (never inside the bot adapter) so any position bias averages out across games.
- **No prose move hints:** Choice labels are bare move strings (`Nf3`, `Bxd5`, `O-O`, `e4`) with no annotations like _"captures queen"_ or _"gives check"_.
- **Strict color balance & opening diversity:** Games start from 120 Stockfish-verified balanced 8-ply openings (`|eval| <= 50 cp`). Every scheduled opening is played **twice** (once as White, once as Black), enforced via `UNIQUE(stage, track, opening_id, white_id, black_id)`. Across the tournament, 14 of 15 models have an exact 50/50 White/Black split.
- **FIDE termination + ply cap:** Checkmate, stalemate, insufficient material, threefold/fivefold repetition, 50/75-move rules, and a 160-ply draw cap are enforced and logged verbatim.

### 3. Single-Move Probe Suite (Step 1)

Before playing full games, each model is evaluated on **30 middlegame positions × 2 independent move-list shuffles** (`60` trials), pre-graded with Stockfish `depth = 12` full `MultiPV`. Every legal move's centipawn evaluation (`cp`, from the side-to-move's perspective) is first converted into a win probability using Lichess's sigmoid (avoiding raw centipawn/mate distortion):

$$\text{Win\%}(\text{cp}) = 50 + 50 \left(\frac{2}{1 + e^{-0.00368208 \cdot \text{cp}}} - 1\right)$$

A chosen move's **Win% drop** is simply $\text{Win\%}(\text{best move}) - \text{Win\%}(\text{chosen move})$ (`0%` if it picks Stockfish's top move; larger if it blunders). Running two independent move-list shuffles per board also directly measures each model's **order-flip rate** (how often changing option ordering changes the chosen move).

#### Converting Mean Win% Drop into a Rough Starting Elo (for Seeding)

To avoid wasting API budget playing a weak model against Stockfish 1320 (or a strong model against random), we run **all 12 calibrated Step 0 local bots** on the **exact same 30 probe positions** (`60` trials each). Because Step 0 already gave each local bot an anchored Elo rating, this builds an empirical lookup curve mapping Mean Win% Drop to Elo:

| Local Bot (Step 0 Reference) | Calibrated Elo | Mean Win% Drop (30 Probes) | Top-1% | Top-3% |
| ---------------------------- | -------------: | -------------------------: | -----: | -----: |
| `sf_skew_b1.80`              |           1807 |                      1.94% |  45.0% |  83.3% |
| `sf_skew_b1.20`              |           1660 |                      2.32% |  50.0% |  83.3% |
| `sf_skew_b0.85`              |           1443 |                      3.60% |  36.7% |  70.0% |
| `sf_anchor_1320` _(anchor)_  |       **1320** |                  **4.15%** |  31.7% |  63.3% |
| `sf_skew_b0.50`              |           1133 |                      5.20% |  23.3% |  61.7% |
| `sf_skew_b0.36`              |            933 |                      7.09% |  18.3% |  50.0% |
| `sf_skew_b0.25`              |            748 |                      7.26% |  21.7% |  55.0% |
| `sf_skew_b0.17`              |            501 |                      9.19% |  11.7% |  35.0% |
| `sf_skew_b0.10`              |            200 |                     17.46% |   6.7% |  20.0% |
| `uniform_random`             |           -152 |                     21.41% |   6.7% |  20.0% |

When a decision model completes Step 1, `estimate_initial_elos_from_probes` sorts these anchor points by Win% drop, finds the two local bots bracketing the model's Mean Win% Drop, and **linearly interpolates** between their Elos (clamping to the top/bottom anchor if outside the range):

- **Example:** `Gemini Decision 2` averaged a **5.19%** Win% drop — sitting right between `sf_anchor_1320` (`4.15%`, 1320 Elo) and `sf_skew_b0.50` (`5.20%`, 1133 Elo). Linear interpolation places its rough starting Elo at `~1135`, so Step 2a immediately seeds it against `sf_skew_b0.50` and `sf_skew_b0.65`.
- **Important:** This interpolated Elo is **only used to pick Step 2a seeding opponents** — final leaderboard Elo ratings come strictly from full-game outcomes in Steps 0, 2, and 3.

### 4. Adaptive Full-Game Matchmaking & Elo Solver (Steps 2–3)

- **Adaptive zoom-in:** After Step 2a seeding (against the 2 nearest estimated anchors) and Step 2b peer round-robin, Step 3 iteratively re-solves ratings and picks the next opponent maximizing **Fisher information** $I_{ij} = p_{ij}(1 - p_{ij})$, where $p_{ij}$ is the expected score between players $i$ and $j$. Because $p(1-p)$ peaks at $p = 0.5$, the scheduler naturally targets competitive ~35%–65% matchups (with a mild penalty against repeating the same opponent, plus forced 2-rung anchor jumps if a model is undefeated or winless against anchors).

#### How the Anchored Elo Solver Works (Bradley-Terry MLE)

Instead of sequential Elo updates (which depend on what order games were played and sensitive K-factors), we solve for every player's Elo **globally across all games at once** via Maximum Likelihood Estimation (MLE):

1. **Variables for a single game $g$** (where player $w$ plays **White** and player $b$ plays **Black**):
    - $R_w, R_b$: the unknown Elo ratings of White and Black.
    - $\gamma_W$: a single global **White first-move advantage** in Elo points, fitted from the data (`+2.5` Elo in our full run).
    - $s_g \in \{1,\; 0.5,\; 0\}$: the **actual game result from White's perspective** (`1` = White win `1-0`, `0.5` = draw `1/2-1/2`, `0` = Black win `0-1`).
    - $E_{wb} \in (0, 1)$: the **expected score for White** predicted by the standard Elo logistic formula given the rating gap:

$$E_{wb} = \frac{1}{1 + 10^{(R_b - R_w - \gamma_W)/400}}$$

_(Intuition: if both players are equal and $\gamma_W = 0$, $E\_{wb} = 0.5$. If White is 400 Elo stronger than Black, $E\_{wb} = \frac{1}{1 + 10^{-1}} \approx 0.909$, i.e. 10:1 odds.)_

2. **Objective (Maximum Likelihood):** The solver chooses the ratings $R$ and White advantage $\gamma_W$ that make all observed game outcomes $s_g$ as probable as possible by maximizing the total log-likelihood:

$$\mathcal{L}(R, \gamma_W) = \sum_{g} \Big[ s_g \ln(E_{w_g b_g}) + (1 - s_g) \ln(1 - E_{w_g b_g}) \Big]$$

_(We add a tiny L2 regularizer $\lambda = 10^{-5}$ that shifts well-connected players by `<0.01` Elo while preventing ratings from diverging to $\pm\infty$ if a player temporarily has a 0% or 100% score.)_

3. **Why one rating must be pinned:** Notice that $E_{wb}$ depends only on the _difference_ $R_b - R_w$ — adding `+500` to every player would produce the exact same predicted scores. Pinning our single reference engine locks the entire scale in place:

```math
$$R_{\text{sf\_anchor\_1320}} = 1320.0$$
```

- **Uncertainty & verification:** 95% confidence intervals are computed via **paired-block bootstrap** (resampling color-swapped opening pairs to preserve the experimental design). All games can be exported directly to standard multi-game PGN (`dchess export-pgn`) for external cross-checking in **Ordo** or **BayesElo**.

---

## Quickstart

### Prerequisites

- Python 3.12+ and [`uv`](https://docs.astral.sh/uv/)
- An `OPENROUTER_API_KEY` (in your shell environment or a gitignored local `.env` file) for running decision models

### Setup & Local Calibration (Step 0, Free)

```bash
# 1. Clone the repository and install dependencies
git clone https://github.com/boongh/decision-chess.git
cd decision-chess
uv sync --extra dev

# 2. Download the latest official Stockfish Linux x86-64 binary into .bin/stockfish
uv run python scripts/fetch_stockfish.py

# 3. Generate balanced 8-ply openings (pre-generated in data/openings_8ply.jsonl)
uv run dchess generate-openings --count 120 --plies 8 --max-abs-cp 50

# 4. Run Step 0 local anchor ladder calibration (multi-process, crash-resumable)
uv run dchess step0-calibrate --pairs 50 --radius 2 --workers 8
```

### Probing & Running Decision Models (Steps 1–3)

```bash
# Step 1: Run single-move probes (Win% drop + order-flip rate) on free models
uv run dchess step1-probe --free-only --track ascii_san_v1

# Steps 2-3: Run adaptive full-game tournament with concurrency and a hard USD budget guard
uv run dchess tournament \
  --track ascii_san_v1 \
  --concurrency 8 \
  --max-cost-usd 0.36

# Solve Joint Global Elo (or add --freeze-step0 for Frozen-Anchor Solve)
uv run dchess solve --joint-track ascii_san_v1 --bootstrap 600

# Export standard PGN for Ordo / BayesElo verification
uv run dchess export-pgn --out runs/export.pgn
```

### Running Tests & Local Web UI

```bash
# Run unit & live Stockfish integration tests
uv run pytest -v && uv run ruff check src tests scripts

# Preview the Astro web app locally (hosted at https://decision-chess.suvijakv.dev/)
cd web && pnpm install && pnpm dev
```

---

## Repository Structure

```text
decision-chess/
├── configs/
│   ├── step0_bots.yaml         # Pinned Stockfish 1320 anchor + 11 rank-skew/random rungs
│   └── models.yaml             # Curated OpenRouter System 1 decision models catalog
├── data/
│   ├── openings_8ply.jsonl     # 120 Stockfish-verified balanced 8-ply opening positions
│   └── step1_probes.jsonl      # 30 middlegame boards with depth-12 full-MultiPV Win% labels
├── docs/assets/                # README SVG charts (leaderboard, probes, format ablation)
├── scripts/
│   └── fetch_stockfish.py      # Official Stockfish universal binary installer (.bin/stockfish)
├── src/decision_chess/
│   ├── bots/
│   │   ├── base.py             # BotAdapter ABC & MoveResult telemetry
│   │   ├── local.py            # UCIBot, RankSkewBot, UniformRandomBot, NoisyBot
│   │   └── openrouter.py       # OpenRouter /api/v1/decisions client & DecisionModelBot
│   ├── representations.py      # Versioned board tracks (ascii_san_v1, fen_uci_v1)
│   ├── openings.py             # Balanced 8-ply opening generator & loader
│   ├── probes.py               # Step 1 probe generator, Lichess Win% drop & flip-rate runner
│   ├── runner.py               # Game loop, FIDE rules, deterministic shuffling, Step 0 pool
│   ├── tournament.py           # Steps 2-3 threaded runner, Fisher-info scheduler & budget guard
│   ├── rating.py               # Anchored Bradley-Terry MLE, bootstrap CIs & PGN exporter
│   ├── storage.py              # Unified SQLite store (games, plies, step1_probes)
│   └── cli.py                  # `dchess` CLI entrypoint
├── tests/                      # Unit, mocked API, and live Stockfish integration tests
└── web/                        # Astro site powering https://decision-chess.suvijakv.dev/
```

---

## License

MIT — see [LICENSE](LICENSE).
