# RegimeSynth — session handoff

Context transfer for a fresh chat. Written 2026-10-12.

Read this before touching anything. Several decisions below were reached by
measurement and cost real time to find; re-deriving or reversing them without
reading the reasoning would lose that work.

---

## 1. What this is

A university Gen AI course project (30% of the grade). A conditional generative
model for options-market data, evaluated on two failures: **does it hallucinate**
(produce output violating domain constraints) and **does it leak its training
data**.

The options market is the *setting*, not the point — it supplies checkable
constraints that a generic time-series generator would not have.

**Deliverables: a demo and a presentation. No written reports.** (This overrides
the assignment PDF, which listed reports; confirmed by the user.)

**Deadline: ten weeks is a ceiling, not a target.** Started mid-September 2026.

- Code: `~/regimesynth` (git, 8 commits, 178 tests passing)
- Engine it builds on: `~/banknifty-backtest` (bootstrapped onto `sys.path` by
  `rs/__init__.py` via `RS_ENGINE_DIR`; never modified)
- Design doc: https://claude.ai/code/artifact/fb330de5-813c-4497-9022-218719f4f86c
  — three tabs: **RegimeSynth** (spec), **In plain language** (non-expert
  explainer), **Hostile rubric** (14 grading criteria with a status dropdown)

---

## 2. Current state

| Part | Module | Status |
|---|---|---|
| Data loader (contract-wise CSV) | `rs/ctp.py` | done |
| Features (smile fit → 4 numbers) | `rs/features.py` | done |
| SVI slice | `rs/svi.py` | done, not yet wired into the generator |
| Windows + regime labels | `rs/dataset.py` | done |
| Privacy splits | `rs/splits.py` | done |
| Axiomatic filter | `rs/axioms.py` | done |
| Metrics / stylized facts | `rs/metrics.py` | done |
| Effective sample size | `rs/ess.py` | done |
| Baselines (bootstrap, GARCH) | `rs/baselines.py` | done |
| **Frozen protocol v1** | `rs/protocol.py` | **frozen — see §5** |
| TCN-GAN | `rs/train.py` | trained twice, 2 bands still failing |
| Scoring | `score_run.py` | done |
| Demo figures | `rs/plots.py` | 2 of 5 screens |
| DP-SGD ablation | — | **not started** |
| Membership inference | — | **not started** |
| SyntheticFeed → backtester | — | **not started** (blocked, see §6) |

```bash
python3 -m unittest discover -s tests   # 178 tests
python3 run_smoke.py                     # end-to-end, no data needed
python3 calibrate.py --cycles 6          # measure real data, set thresholds
python3 train_run.py --epochs 50         # ~5 min/epoch CPU (~4h)
python3 score_run.py out/runs/raw_tcn_gan_seed7.npz
```

Local env: Python 3.9.7, torch 2.8.0 (CPU), numpy, scipy, arch 7.2.0,
matplotlib, sklearn, pandas. **No GPU locally.** User has Colab Pro+;
`colab/train_tcn_gan.ipynb` is a thin launcher — all logic stays in `rs/`.

---

## 3. Findings that cost real time — do not re-derive or undo

**Overnight gaps were contaminating everything.** Windows were sliced from a
cycle's concatenated minutes, so 99% straddled a session boundary and carried
the overnight gap as if it were a minute of trading (the gap is ~10× a median
minute move). Fixing it — windows inside one session, drop each session's first
return — cut pooled excess kurtosis from **123 to 10.5** and the largest
"one-minute" move from 1.76% to 0.54%. `rs/dataset.py` enforces this.

**The reference was in-sample.** Both baselines were originally fitted and scored
on the same windows, and `splits.py` was only used by the smoke script. The split
is now chronological by cycle (29 train / 1 buffer discarded / 7 eval). That
moved τ_int from 246.9 to **162.5**.

**The block bootstrap was crippled by accident.** Resampling each channel with
independent block draws reproduced marginals, clustering and fat tails almost
perfectly while flattening the leverage correlation to exactly **zero** —
invisible in every univariate metric. Joint block draws fixed it. There is a
dedicated test, because the broken version passed every other test it had.

**The filter was checking the wrong quantity.** Implied volatility is unstable
near expiry because `iv = sqrt(w/tau)` divides by a near-zero tau. Total variance
over the same minutes is well behaved. The wing rule now works in variance space
and volatility bands are skipped below `min_tau_for_iv = 5e-4` years. Real-data
rejection went 8.1% → 4.5%.

**`compare(reference, reference)` failed.** Min-ratio bands required a positive
reference and invert on a negative one. A protocol that mis-scores its own
reference is broken. Has its own test now.

**Two GAN defects, both mine, both found by measurement** (see §4).

**Dhan's data is structurally wrong for backtesting.** `/v2/charts/rollingoption`
is their only expired-options endpoint and **the strike changes mid-session as
spot moves** (their own support page confirms it). No re-fetch fixes this.
*However* — it does **not** affect RegimeSynth, because the smile is fitted
per-minute cross-sectionally and never tracks a contract through time. It breaks
only things that hold a position across minutes, i.e. the backtester. This is
why the user's results disagreed with Quantman.

---

## 4. Where the generator stands

Two runs. Both fixes in run 2 came from diagnosing run 1's numbers.

| | real (eval) | bootstrap | GARCH | GAN run 1 | **GAN run 2** |
|---|---|---|---|---|---|
| excess kurtosis | 4.40 | 12.61 | 4.24 | 0.34 | **6.74** ✓ |
| acf \|r\| lag 1 | 0.193 | 0.225 | 0.108 | 0.022 | 0.303 ✗ |
| clustering gap | 0.128 | 0.175 | 0.101 | −0.029 | **0.183** ✓ |
| leverage mean | −0.279 | −0.261 | −0.001 | −0.280 | **−0.350** ✓ |
| share negative | 93% | 93% | 49% | 100% | 100% |
| τ_int (long memory) | **162.5** | 10.0 | 8.3 | 26.6 | 5.6 ✗ |
| raw rejection | — | 0.5% | 0.0% | 0.3% | **0.0%** |

**Run 1 → run 2 fixes:**
- Generator ended in `3.0 * tanh(...)`. Normalisation divides by the 95th
  percentile, so that capped every tail the evaluation measures. The model was
  *forbidden* from fat tails, not failing to learn them. Now linear.
- Critic ended in `h.mean(dim=2)`. A time-average cannot distinguish bunched
  volatility from spread volatility, so the generator had no signal to cluster
  anything. Now pools mean/std/min/max.

**Open failure, with a diagnosis:** τ_int collapsed 26.6 → 5.6 while short-range
clustering overshot (0.303 vs 0.193). The critic's statistics pooling sees the
whole window at once, rewarding global dispersion without caring whether
volatility *persists*. **Proposed fix: segment-wise pooling** — split the window
into chunks, pool each, let the critic compare across them. Long memory is
exactly a cross-segment property. Not yet implemented.

Both baselines also fail v1, for different reasons — the bootstrap overshoots
kurtosis 2.9× (it reproduces the turbulent training period and cannot track a
calmer evaluation period) and GARCH loses leverage entirely. That is the
protocol working, not a reason to loosen it.

---

## 5. Protocol v1 — frozen, versioned, hashed

`rs/protocol.py`. **`PROTOCOL_VERSION = "v1"`,
sha256 `f70ed6596db42bd3c590e4cc2d780ae7112704a34e180f434149d6f0fd4f401b`**,
pinned by a test. Editing the spec fails that test on purpose.

**It is versioned, not immutable.** Finding a genuine bug in the protocol is not
misconduct; silently changing it is. Bump to v2, document what changed and why,
rerun affected experiments, keep the v1 results.

- **Split:** chronological by cycle, 20% eval, 1 buffer cycle discarded.
- **Acceptance: every band must hold simultaneously.** τ_int is the
  *discriminating* metric against the baselines, not the definition of fidelity —
  there is a test asserting that matching τ while destroying leverage still fails.
- **Raw before filtered, always.** Three mandatory numbers: raw rejection rate,
  accepted count, post-filter fidelity. Reporting filtered output alone credits
  the filter with the generator's work.
- **Hard rules** (gate the feed): `finite`, `too_short`, `iv_range`,
  `wing_sanity`, `lee_bound`, `butterfly`.
- **Soft rules** (reported, never reject alone): `return_magnitude`, `kurtosis`,
  `leverage_sign`, `leverage_magnitude`. Real sessions break these at a few
  percent — novel is not impossible.
- Frozen reference: `out/reference_v1.json`. Baselines: `out/baseline_protocol_v1.json`.

**Do not tune anything against evaluation results.** That is what the freeze exists
to prevent.

---

## 6. Data

**Currently training on:** Dhan cache at `~/banknifty-backtest/out/cache` — 386
cycles (BANKNIFTY 37, NIFTY 36, NIFTY weekly 313), 2023-01 → 2026-01. Usable for
the generator (see §3), **not** for backtesting.

Key limitation: strike window is only **±2.1%** of spot, so the smile is fitted
across 2% and extrapolated to 10%. This is the cause of the curvature
instability (99th percentile 486) and the SVI identifiability problem.

**Bought 2026-10-08:** CloudTraderPro NIFTY options, **Jan–Jun 2020, ₹500**.
Contract-wise CSVs, weeklies included, 2011+ archive available.
- 6.07M bars, 27 expiries, **0 OHLC violations, 0 duplicate timestamps, 0%
  zero-volume bars**
- Defect: a leading "20" year fragment on the strike in 2 expiries (6100 →
  206100). **402,981 rows repaired deterministically, 0 dropped.**
- No index series — recovered by put-call parity, validated against COVID
  (12,241 Jan → 8,263 on 19 Mar → 10,289 late Jun, which is what NIFTY did)
- **Moneyness span 0.066 in January → 0.634 in April**, against Dhan's permanent
  0.042. Nine times wider, and widest exactly during the crisis.
- **Not yet built into a training set.** `rs/ctp.py` loads it; the windows are
  not made.

**Recommended remaining purchases (₹500 per 6 months, NIFTY):**

| period | why | cost |
|---|---|---|
| 2020 H2 | recovery — gives the regime conditioning its contrast | ₹500 |
| 2026 H1 | **sealed holdout**, same vendor, chronologically after training | ₹500 |
| *then stop* | | **₹1,500 all-in** |
| 2018 H2 / 2019 H1 / 2022 H1 | only if measurement shows data is the constraint | ₹1,500 |

Evidence says **architecture is the binding constraint, not data**: run 2 moved
four failing bands to two on the same data, from an architecture change alone.

**Rejected:** TrueData (₹13,999/yr options + ₹4,999/yr index + 18% GST, ~19×
more expensive; sample was flawless and they are an authorised vendor, so keep
them as a provenance fallback — **an NDA is already signed**, clause 3.2 says
data must terminate at the recipient's systems, so **do not paste raw vendor
data into a chat**; analyse locally and surface aggregates only).

---

## 7. Open items, in order

1. **Segment-wise critic pooling** to recover long memory (§4). Highest value.
2. **Build the 2020 training set** from `rs/ctp.py` → recalibrate → **protocol
   v2** (new data means a new frozen reference; document the bump).
3. Wire **SVI** into the generator's output (currently the quadratic is used).
4. **DP-SGD ablation** (needs Opacus) and the **membership-inference attack** —
   the attack must be shown to work against the *non-private* model first, or a
   failed attack proves nothing.
5. **Ablation matrix**: base → +regime → +constraints → +leverage penalty → +DP.
6. Demo screens 3–5 and the presentation.
7. *Enhancement, gated on the floor landing:* a **second market fork** —
   Deribit BTC/ETH options, free, no API key, and every trade already carries
   `iv` and `index_price`. The point is not "we also ran crypto": it is that the
   **hard constraints should transfer unchanged while the soft bands need
   recalibration**, which demonstrates the hard/soft split instead of asserting
   it. Pre-register that both markets get reported, pass or fail. Recommend
   dropping signature-MMD from the enhancement tier in its favour.
8. *Blocked on fixed-contract data:* SyntheticFeed → backtester, the wings-fork
   test, spread sensitivity. This is Tier C and the first thing to cut.

---

## 8. How the user wants to work

- **Bundle 3–5 related concepts per explanation**, with short examples. Not one
  at a time, not a huge dump.
- **No unverified assumptions on graded work.** Source domain facts or label them
  as assumptions explicitly. A past project was marked down for unflagged
  assumed data.
- Budget-conscious — data purchases come out of pocket for a coursework project.
- Was mid-way through a part-by-part code walkthrough: Part 1 (data layer) done,
  **Part 2 (features) is next**. The map is: data → features → windows →
  generator → filter → measurement → baselines → protocol → scoring.

## 9. Claims that must not be made

The design doc was hardened against a hostile review. Do not reintroduce:

- that synthetic samples add **statistical weight** (they add Monte Carlo
  scenarios from a learned distribution; the dataset is no larger)
- that the model generates **regimes the historical record never produced**
  (it samples low-frequency combinations of *observed* behaviour)
- that the model is **private** (membership inference measures *vulnerability*;
  a failed attack bounds only what that attack could find)
- that the output is **arbitrage-free** (butterfly arbitrage within one expiry is
  tested; calendar arbitrage across expiries is not)
- that the 5% rejection threshold is anything but a **pre-registered engineering
  criterion**
- that the wings fork **will** be flagged as fragile (it is a hypothesis; a null
  result is reported as a null result)

Effective sample size is **~1,360** (|returns|, τ_int 190 over the full Dhan
set) — not 8,635 windows, and not 37 cycles. Quote it as an estimate under a
stated methodology, not a count of independent examples.
