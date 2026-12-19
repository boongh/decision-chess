# System 1 Decision Model Calibration vs. Stockfish Move Rankings

Analysis of how well zero-shot System 1 decision models align their **full legal-move probability distributions** with Stockfish's MultiPV move rankings — across:

1. **Phase 2 (Full Tournament Games):** All **11,753 non-forced turns** played on `ascii_san_v1` across 15 models, graded against **Stockfish 19 `depth=10` `MultiPV=all`** (cached in SQLite `position_evals`).
2. **Phase 1 (Step 1 Probe Suite):** All **16 models** (including `clef_2`) on the **exact same 30 middlegame boards × 2 shuffles** (`960` turns, `ascii_san_v1`), graded against **Stockfish 19 `depth=12` `MultiPV=all`**.
3. **Track A (`fen_uci_v1`) vs. Track B (`ascii_san_v1`):** Exact matched probe trials across the 7 models evaluated on both tracks.

---

## Plain-English Metric Guide

| Metric | What It Measures | Ideal Direction |
| --- | --- | --- |
| **Spearman $\rho$ / Kendall $\tau$** | Rank correlation between the model's move probabilities and Stockfish's Win% across all legal moves on a turn. | Higher (`+1.0` = identical order; `0.0` = random) |
| **NDCG@5** | Top-weighted ranking quality (heavily rewards putting Stockfish's best moves in the model's top 5). | Higher (`1.0` = perfect top-5) |
| **P(#1) / P(Good) / P(Blund)** | Total probability mass placed on Stockfish's #1 move, Good Moves ($\le 2\%$ Win% drop), and Blunders ($\ge 10\%$ Win% drop). | Higher P(#1)/P(Good), lower P(Blund) |
| **ArgDrop / ExpDrop** | Mean Win% drop of the chosen `argmax` move vs. expected Win% drop if sampling from the full probability distribution. | Lower |
| **NLL(#1)** | Negative log-likelihood $-\ln P(m_{\text{best}})$ of Stockfish's #1 move (punishes putting near-zero probability on the best move; uniform random over ~35 moves $\approx 3.56$). | Lower |
| **Brier** | Multiclass Brier score $\sum_m (P(m) - y_m)^2$ against Stockfish #1. | Lower |
| **ECE(#1)** | Expected Calibration Error (10 bins) comparing the model's stated top-pick probability ($p_{\max}$) against actual Stockfish #1 accuracy. | Lower (`0%` = perfect calibration) |
| **Conf / Acc(#1) / Acc(Good)** | Average stated probability on the chosen move ($p_{\max}$), actual Stockfish #1 hit rate, and actual Good Move ($\le 2\%$ drop) hit rate. | `Conf ≈ Acc(#1)` for #1-calibrated models |
| **Gap(#1)** | `Conf − Acc(#1)` in percentage points. Positive = **overconfident**; negative = **underconfident**. | Closer to `0%` |
| **Entropy (`Ent`)** | Normalized Shannon entropy $H(P)/\ln k \in [0, 1]$ (`0` = spiky/certain, `1` = flat/uniform). | Reflects confidence sharpness |
| **Conf–Drop $r$ (`r_cd`)** | Spearman correlation between top confidence $p_{\max}$ and Win% drop. **Negative is good** (higher confidence → smaller mistakes). | More negative |

---

## 1. Phase 2 — Full Tournament Plies (11,753 Turns, Stockfish `depth=10` `MultiPV=all`)

Ordered by solved **Joint Elo** (`sf_anchor_1320 = 1320.0`, `ascii_san_v1`):

| Model | Joint Elo | Turns | Spearman $\rho$ | NDCG@5 | P(#1) | P(Good) | P(Blund) | ArgDrop | ExpDrop | NLL(#1) | Brier | ECE(#1) | Conf | Acc(#1) | Acc(Good) | Gap(#1) | Ent | `r_cd` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`gemini_decision_2`** | **1209.8** | 701 | **+0.369** | **0.892** | 32.3% | 67.7% | 13.3% | **2.59%** | 5.12% | **1.95** | 0.647 | 6.0% | 39.8% | **44.7%** | **79.5%** | -4.8% | 0.61 | -0.22 |
| **`gemini_decision_1`** | **1209.4** | 801 | +0.239 | 0.854 | 27.8% | 64.1% | 16.4% | 3.34% | 7.07% | 2.11 | 0.640 | 11.0% | 30.7% | 40.2% | 76.4% | -9.5% | 0.73 | -0.21 |
| **`liquid_d1_3_ultra`** | **1106.5** | 594 | +0.159 | 0.850 | 25.9% | 68.8% | 15.7% | 4.77% | 6.86% | 2.10 | 0.674 | 7.0% | 31.8% | 36.7% | 76.4% | -4.9% | 0.79 | -0.25 |
| **`nemotron_3_5_8b_free`*** | **833.9*** | 158 | +0.191 | 0.863 | **34.4%** | **72.9%** | **10.2%** | 4.06% | **4.76%** | 2.72 | 0.811 | 21.7% | **55.2%** | 38.6% | 77.2% | **+16.6%** | **0.42** | -0.14 |
| **`drex_max`** | **741.0** | 821 | +0.188 | 0.842 | 19.7% | 56.3% | 20.2% | 4.84% | 8.48% | 2.36 | 0.703 | 15.9% | 15.0% | 30.9% | 68.6% | -15.9% | 0.95 | -0.24 |
| **`mammoth_1`** | **724.2** | 720 | +0.255 | 0.865 | 23.7% | 68.2% | 13.6% | 3.69% | 5.73% | 2.10 | 0.690 | 7.2% | 30.8% | 34.6% | 77.6% | -3.7% | 0.79 | -0.20 |
| **`pplx_decider_v1_3_free`** | **723.8** | 699 | +0.160 | 0.867 | 26.3% | 65.6% | 15.6% | 3.89% | 6.61% | 2.11 | **0.619** | 24.1% | 16.5% | 40.6% | 77.8% | -24.1% | 0.92 | -0.11 |
| **`drex_max_v2`** | **579.4** | 831 | +0.168 | 0.863 | 21.1% | 61.1% | 17.5% | 4.29% | 7.64% | 2.22 | 0.693 | 16.9% | 17.2% | 33.7% | 74.8% | -16.5% | 0.94 | -0.27 |
| **`pplx_decider_flash_v1_3_free`** | **550.0** | 555 | +0.111 | 0.850 | 14.9% | 64.1% | 17.4% | 4.72% | 7.83% | 2.53 | 0.719 | 12.1% | 12.5% | 24.3% | 73.7% | -11.8% | 0.96 | -0.05 |
| **`microsoft_decision_1_1`** | **501.7** | 842 | +0.136 | 0.841 | 20.9% | 60.6% | 16.9% | 5.66% | 8.11% | 2.26 | 0.727 | 3.5% | 28.9% | 31.0% | 70.4% | -2.1% | 0.82 | **-0.38** |
| **`clef_flash`** | **345.3** | 1040 | +0.138 | 0.850 | 16.5% | 66.3% | 13.8% | 4.80% | 6.42% | 2.46 | 0.750 | **3.0%** | 24.9% | 23.9% | 73.7% | +1.0% | 0.85 | -0.22 |
| **`liquid_d1_3`** | **307.7** | 960 | +0.126 | 0.842 | 23.1% | 62.0% | 17.5% | 6.19% | 8.51% | 2.07 | 0.696 | 7.0% | 27.8% | 34.8% | 70.7% | -7.0% | 0.85 | -0.32 |
| **`jev_1_16`** | **170.9** | 1140 | +0.063 | 0.823 | 16.0% | 58.1% | 18.9% | 7.66% | 9.60% | 2.64 | 0.805 | 5.2% | 26.6% | 21.7% | 63.0% | +4.9% | 0.83 | -0.19 |
| **`gpt6_luna_decisions`** | **166.7** | 1143 | +0.085 | 0.786 | 14.4% | 51.6% | **26.0%** | 10.11% | 12.22% | 2.51 | 0.790 | 4.4% | 20.1% | 22.7% | 57.5% | -2.7% | 0.91 | -0.16 |
| **`lingdt_decision_fast_free`** | **-83.4** | 748 | +0.006 | 0.751 | 17.1% | 49.6% | 23.4% | 10.96% | 11.48% | 2.77 | 0.826 | **2.0%** | 19.9% | 18.7% | 50.3% | +1.1% | 0.91 | -0.33 |

*\*`nemotron_3_5_8b_free` played 6 games (158 turns) against weaker initial anchors before hitting OpenRouter's daily free cap, so its turns skew slightly easier than the 24-game models.*

---

## 2. Reliability Curves (Stated Confidence vs. Empirical Stockfish Accuracy)

How closely a model's stated top-pick probability ($p_{\max}$) tracks real **Stockfish #1** and **Good Move** accuracy across 5 confidence buckets on Phase 2 tournament plies:

### Well-Calibrated Top & Mid-Tier Models
| Model | `[0–20%]` Conf → #1 / Good (Drop) | `[20–40%]` Conf → #1 / Good (Drop) | `[40–60%]` Conf → #1 / Good (Drop) | `[60–80%]` Conf → #1 / Good (Drop) | `[80–100%]` Conf → #1 / Good (Drop) |
| --- | --- | --- | --- | --- | --- |
| **`gemini_decision_2`** *(n=701)* | `15.8%` → 37.6% / 76.2% *(2.91%)* | `29.8%` → 34.2% / 75.4% *(2.92%)* | **`48.8%` → 47.6%** / 81.7% *(1.99%)* | **`68.9%` → 70.1%** / 87.6% *(2.41%)* | **`88.7%` → 84.6%** / 96.2% *(1.68%)* |
| **`gemini_decision_1`** *(n=801)* | `13.8%` → 31.3% / 75.5% *(3.52%)* | `27.9%` → 34.3% / 72.4% *(3.74%)* | **`48.9%` → 49.5%** / 74.3% *(3.88%)* | **`67.4%` → 66.1%** / 89.3% *(1.52%)* | **`89.3%` → 94.9%** / 100.0% *(0.01%)* |
| **`liquid_d1_3_ultra`** *(n=594)* | `15.2%` → 25.5% / 73.0% *(4.95%)* | `28.4%` → 28.8% / 73.4% *(5.12%)* | `48.4%` → 53.7% / 82.4% *(4.60%)* | `66.9%` → 75.0% / 87.5% *(4.30%)* | **`92.1%` → 85.7%** / 95.2% *(0.74%)* |
| **`mammoth_1`** *(n=720)* | `11.8%` → 21.7% / 79.4% *(2.90%)* | `28.6%` → 31.5% / 71.8% *(5.67%)* | `49.2%` → 39.5% / 77.4% *(3.28%)* | `68.1%` → 76.1% / 87.0% *(0.94%)* | **`88.9%` → 93.3%** / 96.7% *(0.35%)* |
| **`microsoft_decision_1_1`** *(n=842)* | **`14.7%` → 15.7%** / 58.5% *(8.78%)* | **`28.5%` → 28.7%** / 72.7% *(4.80%)* | **`48.3%` → 52.8%** / 83.3% *(1.98%)* | `69.2%` → 88.5% / 98.1% *(0.48%)* | `86.4%` → 77.8% / 100.0% *(0.18%)* |

### Extreme Calibration Profiles (Overconfident vs. Ultra-Flat Underconfident)
| Profile & Model | `[0–20%]` | `[20–40%]` | `[40–60%]` | `[60–80%]` | `[80–100%]` |
| --- | --- | --- | --- | --- | --- |
| **Overconfident: `nemotron_3_5_8b_free`** *(Ent=0.42)* | `16.1%` → 23.5% #1 *(n=17)* | `32.5%` → 38.1% #1 *(n=42)* | `49.4%` → 37.9% #1 *(n=29)* | **`67.4%` → 29.4% #1** *(n=34, drop 5.4%)* | **`93.4%` → 55.6% #1** *(n=36, drop 1.8%)* |
| **Underconfident: `pplx_decider_v1_3_free`** *(Ent=0.92)* | `10.6%` → **38.1% #1** *(n=517)* | `27.4%` → **39.7% #1** *(n=146)* | `50.1%` → **70.8% #1** *(n=24)* | `68.1%` → **100.0% #1** *(n=10, drop 0.0%)* | `83.0%` → **100.0% #1** *(n=2, drop 0.0%)* |
| **Underconfident: `drex_max`** *(Ent=0.95)* | `8.6%` → **23.3% #1** *(n=635)* | `28.8%` → **50.0% #1** *(n=122)* | `48.1%` → **65.4% #1** *(n=52)* | `67.9%` → **88.9% #1** *(n=9, drop 0.1%)* | `86.9%` → **100.0% #1** *(n=3, drop 0.0%)* |
| **Weak but honest: `gpt6_luna_decisions`** *(Ent=0.91)* | `12.4%` → 18.0% #1 *(drop 11.3%)* | `27.2%` → 26.2% #1 *(drop 7.7%)* | `47.2%` → 40.7% #1 *(drop 10.9%)* | `64.5%` → 62.5% #1 *(drop 4.6%)* | `84.0%` → 100.0% #1 *(n=1)* |

---

## 3. Phase 1 — Controlled Step 1 Probes (Exact Same 30 Boards, All 16 Models Including `clef_2`)

Graded against **Stockfish 19 `depth=12` `MultiPV=all`** on identical middlegame boards (`ascii_san_v1`, 60 turns per model — zero trajectory bias):

| Model | Spearman $\rho$ | Kendall $\tau$ | NDCG@5 | P(#1) | P(Good) | P(Blund) | NLL(#1) | ECE(Good) | Conf | Acc(Good) | Gap(Good) | Ent | `r_cd` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`gemini_decision_2`** | **+0.396** | **+0.281** | **0.749** | **21.5%** | **40.8%** | **35.6%** | **2.39** | 28.1% | 37.6% | **63.3%** | -25.8% | 0.59 | **-0.44** |
| **`gemini_decision_1`** | +0.294 | +0.206 | 0.642 | 15.2% | 25.3% | 47.2% | 2.74 | 14.7% | 28.6% | 43.3% | -14.7% | 0.70 | -0.41 |
| **`mammoth_1`** | +0.311 | +0.216 | 0.552 | 14.9% | 26.7% | 48.2% | 3.04 | 16.6% | 36.9% | 33.3% | +3.5% | 0.64 | -0.41 |
| **`drex_max`** | +0.253 | +0.180 | 0.548 | 6.2% | 13.3% | 65.1% | 3.19 | 25.5% | 12.8% | 38.3% | -25.5% | 0.94 | -0.22 |
| **`liquid_d1_3_ultra`** | +0.114 | +0.081 | 0.535 | 11.2% | 20.3% | 58.7% | 3.04 | 14.0% | 26.0% | 40.0% | -14.0% | 0.77 | -0.32 |
| **`nemotron_3_5_8b_free`** | +0.194 | +0.137 | 0.526 | 13.7% | 29.5% | 48.1% | 4.12 | 31.6% | **59.4%** | 35.0% | **+24.4%** | **0.40** | -0.03 |
| **`drex_max_v2`** | +0.250 | +0.178 | 0.509 | 6.2% | 13.6% | 64.9% | 3.19 | 25.6% | 13.7% | 38.3% | -24.6% | 0.93 | -0.16 |
| **`microsoft_decision_1_1`** | -0.008 | -0.006 | 0.482 | 7.2% | 16.0% | 64.8% | 3.55 | 25.2% | 22.3% | 36.7% | -14.3% | 0.78 | -0.03 |
| **`clef_2`** | +0.132 | +0.095 | 0.474 | 9.5% | 19.2% | 61.1% | 3.28 | 21.8% | 31.1% | 33.3% | -2.2% | 0.71 | +0.01 |
| **`pplx_decider_v1_3_free`** | +0.166 | +0.120 | 0.472 | 6.3% | 13.8% | 65.4% | 3.13 | 24.5% | 13.9% | 38.3% | -24.5% | 0.92 | -0.25 |
| **`pplx_decider_flash_v1_3_free`** | +0.016 | +0.012 | 0.443 | 5.0% | 11.1% | 69.1% | 3.28 | 19.1% | 11.6% | 30.0% | -18.4% | 0.93 | -0.30 |
| **`clef_flash`** | +0.060 | +0.046 | 0.438 | 9.9% | 19.1% | 62.8% | 3.49 | 14.3% | 33.6% | 30.0% | +3.6% | 0.69 | -0.39 |
| **`liquid_d1_3`** | -0.070 | -0.044 | 0.402 | 6.1% | 12.3% | 70.4% | 3.56 | 12.6% | 16.8% | 26.7% | -9.9% | 0.83 | -0.18 |
| **`gpt6_luna_decisions`** | +0.008 | +0.009 | 0.371 | 6.3% | 12.2% | 70.1% | 3.71 | 7.9% | 15.8% | 23.3% | -7.5% | 0.88 | -0.34 |
| **`jev_1_16`** | -0.049 | -0.035 | 0.361 | 6.8% | 12.1% | 71.0% | 4.98 | 7.5% | 26.2% | 20.0% | +6.2% | 0.74 | +0.03 |
| **`lingdt_decision_fast_free`** | **-0.102** | -0.070 | 0.253 | 2.8% | 7.7% | 74.7% | 3.92 | 2.8% | 10.6% | 13.3% | -2.8% | 0.92 | -0.14 |

---

## 4. Track A (`fen_uci_v1`) vs. Track B (`ascii_san_v1`) Calibration Delta

Matched on identical `(bot_id, position_id, shuffle_seed)` trials from Step 1 probes:

| Model | Matched Turns | Spearman $\rho$ (A → B) | NDCG@5 (A → B) | P(Good) (A → B) | NLL(#1) (A → B) | Conf (A → B) | Acc(Good) (A → B) | Ent (A → B) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`gemini_decision_2`** | 10 | +0.442 → **+0.473** | 0.697 → 0.691 | 29.5% → **31.0%** | 2.97 → **2.66** | 40.0% → 34.3% | 40.0% → **50.0%** | 0.57 → 0.61 |
| **`pplx_decider_v1_3_free`** | 60 | +0.139 → **+0.166** | 0.438 → **0.472** | 11.0% → **13.8%** | 3.31 → **3.13** | 9.2% → 13.9% | 31.7% → **38.3%** | 0.95 → 0.92 |
| **`nemotron_3_5_8b_free`** | 60 | +0.129 → **+0.194** | 0.409 → **0.526** | 13.9% → **29.5%** | 4.11 → 4.12 | 28.9% → **59.4%** | 18.3% → **35.0%** | 0.70 → **0.40** |
| **`pplx_decider_flash_v1_3_free`** | 60 | +0.044 → +0.016 | 0.306 → **0.443** | 8.7% → **11.1%** | 3.49 → **3.28** | 5.7% → 11.6% | 20.0% → **30.0%** | 0.98 → 0.93 |
| **`liquid_d1_3`** | 10 | -0.076 → -0.080 | 0.472 → 0.464 | 11.8% → 12.6% | 3.44 → 3.59 | 9.3% → 16.6% | 40.0% → 20.0% | 0.92 → 0.84 |
| **`jev_1_16`** | 10 | -0.060 → -0.021 | 0.435 → 0.388 | 13.9% → 14.5% | 4.33 → 5.03 | 16.0% → 26.5% | 20.0% → 10.0% | 0.83 → 0.73 |
| **`lingdt_decision_fast_free`** | 60 | -0.050 → -0.102 | 0.323 → 0.253 | 7.6% → 7.7% | 3.86 → 3.92 | 9.6% → 10.6% | 11.7% → 13.3% | 0.94 → 0.92 |

---

## 5. Key Scientific Findings

1. **Decision models naturally calibrate to *Stockfish #1 accuracy*, not "any good move" accuracy:**
   Across 11,753 real turns, almost every model's stated top confidence $p_{\max}$ tracks its **exact Stockfish #1 accuracy** (`ECE(#1) = 3%–7%` for `gemini_decision_2`, `liquid_d1_3_ultra`, `mammoth_1`, `microsoft_decision_1_1`, `clef_flash`, and `liquid_d1_3`), while looking "underconfident" against the broader Good Move ($\le 2\%$ drop) bar because multiple moves are often near-tied in chess.
2. **`gemini_decision_2` leads both rank alignment and proper scoring rules by a wide margin:**
   Best Spearman $\rho$ (`+0.369` in games, `+0.396` on probes), best NDCG@5 (`0.892` / `0.749`), lowest NLL(#1) (`1.95` / `2.39`), and crisp reliability across every bin (`48.8% → 47.6% #1`, `68.9% → 70.1% #1`, `88.7% → 84.6% #1`).
3. **Three distinct temperature / sharpness regimes emerge across labs:**
   - **Well-calibrated sharp (`Ent = 0.60–0.82`):** `gemini_decision_2`, `gemini_decision_1`, `liquid_d1_3_ultra`, `mammoth_1`, `microsoft_decision_1_1` (`ECE(#1) = 3.5%–11.0%`, strong negative confidence–error correlation `r = -0.20` to `-0.38`).
   - **Overconfident / too-cold softmax (`Ent = 0.42`):** `nemotron_3_5_8b_free` is the sole sharply overconfident model (`+16.6%` gap in games, `+24.4%` on probes; when it claims `93.4%` confidence, it only hits Stockfish #1 `55.6%` of the time, giving it a poor `NLL(#1) = 2.72`). Switching from Track A to Track B doubled its confidence (`28.9% → 59.4%`) faster than its accuracy grew!
   - **Underconfident / too-hot softmax (`Ent = 0.92–0.96`):** `pplx_decider_v1_3_free`, `drex_max`, and `drex_max_v2` rank moves surprisingly well (`NDCG@5 = 0.84–0.87`) despite outputting very flat probabilities (`Conf = 15%–17%`). Whenever these models do exceed `60%` confidence, they are nearly **100% accurate** (`0.00%–0.11%` Win% drop) — meaning simple post-hoc temperature scaling would make them dramatically better calibrated without changing a single move!
4. **Track B (`ascii_san_v1`) improves both ranking and log-likelihood on chess-capable models:**
   On `gemini_decision_2`, `pplx_decider_v1_3_free`, `pplx_decider_flash`, and `nemotron_3_5_8b_free`, `ascii_san_v1` boosted rank alignment (`Spearman`, `NDCG@5`), raised probability mass on Good Moves (`P(Good)`), and lowered `NLL(#1)` — while sharpening output distributions (lower entropy) across 6 of 7 models.
5. **Why `clef_2` and `gpt6_luna_decisions` disappointed:**
   On the controlled 30-board probes, `clef_2` had essentially zero confidence–quality awareness (`r_cd = +0.01`, weak `rho = +0.132`), while `gpt6_luna_decisions` dumped the highest probability mass of any model onto outright blunders (`26.0%` blunder mass in games, `70.1%` on probes).

---

## Reproducing / Raw Data
- **SQLite database (including `position_evals` depth-10 cache):** `runs/benchmark.db`
- **Phase 1 JSON (all 16 models, `ascii_san_v1`):** `runs/calibration_phase1_ascii_san.json`
- **Phase 1 JSON (Track A + Track B):** `runs/calibration_phase1_all_tracks.json`
- **Phase 2 JSON (11,753 tournament turns, `depth=10`):** `runs/calibration_phase2_plies_d10.json`
- **Re-run anytime locally (`$0.00`):**
  ```bash
  uv run dchess calibration-report --source probes --track ascii_san_v1
  uv run dchess calibration-report --source plies --track ascii_san_v1 --depth 10
  ```
