# RegimeSynth

A generative model for options-market data — evaluated on whether it lies about
the markets it simulates, and whether it leaks what it learned from.

Sits beside `~/banknifty-backtest` and reuses its engine (feeds, pricing,
calendar, cache). Nothing in that repo is copied or modified, the same
arrangement QuantLab uses.

## Run it, and check it

Nothing below needs market data. The generator checkpoints ship with the
repository (1.6 MB each), because inference needs weights and training needs
data — see **[DEPLOY.md](DEPLOY.md)** for that boundary and for Docker.

```bash
make doctor   # what this machine has, and what it is missing
make setup    # pinned dependencies
make verify   # does this checkout reproduce the published results?
make serve    # the scenario service at http://127.0.0.1:8800/
```

`make verify` re-derives rather than re-reads: it recomputes the frozen
protocol's SHA-256 **from the code** and matches it against all 57 artifacts
claiming it, re-hashes every file in the manifest, re-checks that no trading day
serves two splits, and recomputes the band arithmetic behind the headline table.
`make deep` additionally reloads the checkpoint, regenerates the sealed June 2020
sessions at the recorded seed and reproduces all 13 metrics — currently
**bit-exact**, 43 checks, 0 failed, 0 skipped.

```bash
make test                             # 239 tests
python3 build_v2.py                   # protocol v2 inputs + frozen references
python3 evaluate_v2.py --dataset bnf_2023 --checkpoint out/runs/tcn_gan_seed7.pt --label gan_run2
python3 evaluate_v2.py --dataset nifty_2020 --checkpoint out/runs_v2/nifty_2020/tcn_gan_seed7.pt --label gan_2020
python3 make_figures.py               # every demo figure, from saved results
python3 seal.py status                # the June 2020 holdout: opened once, 2026-11-26
```

## Stress testing and model risk

`MODEL_CARD.md` is the summary. In short: your expiry-day strangle runs on real
and generated BankNifty expiry days through QuantLab's own executor
(`stress_run.py`); `overfit_run.py` asks whether the chosen strike/stop setting
is an edge or luck (Deflated Sharpe, probability of backtest overfitting);
`ml_scores_run.py` gives the TimeGAN discriminative and predictive scores;
`drift_run.py` watches whether the market has left the training range;
`scenario_api.py` serves generated sessions and their risk over HTTP; and
`export_dashboard.py` feeds the RegimeSynth Risk Desk dashboard. Generated
returns are drift-calibrated by default (`rs/calibration.py`) because both
models drift (BankNifty down near expiry, NIFTY 2020 up). The calibration fixes
the average only; `drift_by_condition.py` measures what is left per regime and
days to expiry, and every API response carries a `drift_check`. A drift penalty
in training was tried and rejected by a rule fixed beforehand: it removes the
drift but costs volatility clustering. See the model card's limitations.

## Protocol v2 — read this before the v1 sections below

Protocol v1 had two bugs serious enough to change its conclusions, both found
by measurement and both fixed in v2 (`rs/protocol.py`, sha256 `311361ec…`,
frozen at commit `f0de452`). v1 is kept byte-identical and its results stay
verifiable.

**The long-memory metric measured stacking, not markets.** v1 computed τ_int
of |returns| over every evaluation window concatenated in date order. On real
data alone:

| same real windows, measured as | τ_int |
| --- | --- |
| v1: stacked in date order (adjacent windows overlap 90%) | 162.5 |
| one window per session, date order | 59.2 |
| same windows, shuffled | 22.0 |
| **v2: inside each window** | **3.65** |

Synthetic data with no memory at all scores 186.3 on the v1 metric and 1.0 on
the v2 one. Every long-memory claim below this section — "neither reference can
reach it", "the discriminating metric", the reading of the block-joins figure —
rests on the v1 number and is withdrawn. v2 measures persistence inside a
window (`tau_int_within`) and level spread between windows
(`level_dispersion`) separately, both invariant to window order.

**Two "hard" rules were calibrated habits.** The hard IV band was BankNifty
2023–25's own range ([6.5%, 52%]); real March 2020 IV ran at 80–105%, so the
filter rejected 14.2% of genuine 2020 windows. v2 hard rules use fixed bounds
written into the spec; the calibrated bands are soft rules, reported only. Real
2020 hard rejection: 14.2% → 0.0%.

v2 also: conditions generation on evaluation windows one-to-one (v1 used
training windows), fits regime thresholds on training sessions only (v1 fitted
them per split, mislabelling 258 of 390 evaluation windows), gives the baselines
the same conditioning, adds a pre-registered memorization test with a positive
control, and adds a second dataset — NIFTY 2020, the COVID crash — with June
sealed until the final model exists.

BankNifty under v2, every candidate conditioned identically:

| | kurtosis | acf \|r\| | leverage | share neg | τ within | level spread | raw violations | bands failed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| real (eval) | 4.40 | 0.193 | −0.279 | 93.1% | 3.65 | 0.224 | — | |
| block bootstrap | 20.75 | 0.245 | −0.277 | 95.6% | 7.58 | 0.212 | 0.5% | 2 |
| GJR-GARCH | 17.76 | 0.175 | 0.000 | 51.3% | 7.57 | 0.206 | 1.0% | 4 |
| **GAN run 2** | 6.06 | 0.282 | −0.293 | 98.7% | 4.10 | **0.110** | **0.0%** | **1** |

The generator's one failure — volatility level does not vary enough between
sessions (ratio 0.49 against a 0.50 floor) — goes with a weak response to the
regime it is asked for. Memorization on this dataset is inconclusive by the
pre-registered rule (the copier was caught on copy rate, 100%, but its AUC was
0.846 < 0.90, because 2,000 copies cover only 75% of 1,450 members). See
`HANDOFF.md` §3–§5 for the full account.

NIFTY 2020 under v2 (trained January–April, scored once on 11 May sessions):

| | kurtosis | acf \|r\| | leverage | share neg | τ within | level spread | raw violations | bands failed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| real (eval) | 3.41 | 0.131 | −0.280 | 100% | 5.46 | 0.180 | — | |
| block bootstrap | 15.78 | 0.423 | −0.195 | 100% | 13.70 | 0.626 | 0 of 33 | 4 |
| GJR-GARCH | 12.48 | 0.355 | −0.008 | 51.5% | 8.58 | 0.496 | 0 of 33 | 5 |
| **GAN (2020)** | 3.66 | 0.170 | −0.276 | 100% | 3.18 | 0.252 | 0 of 33 | **0** |

It passes every band and, unlike the BankNifty model, delivers the regime it is
asked for (stressed ÷ calm volatility 6.15 against 6.23 real). But the
memorization test **flags** it: 6.7% of generated windows sit inside the copy
line, against a 5% limit (membership AUC 0.44; control caught). `diagnose_2020.py`
finds the evidence for copying weak, but the pre-registered flag stands.

**Sealed June 2020 holdout, opened once (2026-11-26):** on 18 sessions nothing
was tuned against, the generator again fails **0 of 8** bands (bootstrap 4,
GARCH 5), though two passes are narrow (clustering gap 0.065 vs floor 0.060;
persistence 2.66 vs 2.28). `out/sealed/opened.json`; table in the model card.

## Why the data feed barely matters here

The engine already draws its boundary in the right place. Every feed —
`MockFeed`, `CachedFeed`, `DhanFeed` — implements `CandleFeed`, a single method
yielding `MarketSnapshot` objects. Nothing downstream knows or cares where a
snapshot came from.

RegimeSynth reads snapshots, never a vendor. So switching from Dhan to TrueData
touches:

| Changes | Does not change |
| --- | --- |
| One new module: a client plus a `TrueDataFeed(CandleFeed)` | `MarketSnapshot` itself |
| The fetch scripts that call it | `CachedFeed` and everything already cached |
| Symbol naming and strike/expiry enumeration | Every strategy, the executor, portfolio, costs |
| Timestamp timezone handling | All of RegimeSynth — features, filter, metrics, splits |

One change would be additive rather than a swap: TrueData carries **bid/ask**,
which Dhan's cache does not. `MarketSnapshot.chain` holds a single premium per
strike, so quotes would need a parallel optional field. Nothing breaks if it is
absent — which is what keeps it additive.

## Layout

| File | What it does |
| --- | --- |
| `rs/features.py` | Snapshots → per-minute features: log return, ATM implied vol, skew slope, curvature, time to expiry. Fits a quadratic to each minute's smile and flattens the wings to a linear, floored tail. |
| `rs/axioms.py` | The axiomatic filter. Path-level rules a real market never breaks, plus the rejection rate that is the hallucination headline number. |
| `rs/metrics.py` | Stylized facts, leverage correlation, block-bootstrap confidence intervals for overlapping windows. |
| `rs/splits.py` | Member / non-member day splits for the privacy attack: non-overlapping blocks with a buffer between them. |
| `rs/dataset.py` | Cycles → overlapping training windows that never cross an expiry, each labelled calm / normal / stressed from trailing realized volatility. Exports `.npz` for Colab. |
| `rs/config.py` | Turns a calibration run into filter thresholds, so the limits come from the market rather than from intuition. |
| `rs/svi.py` | Raw SVI: the smile form the generator emits. Linear wings by construction, Lee's bound as a parameter check, butterfly arbitrage tested on reconstructed prices. |
| `rs/ess.py` | Effective sample size per functional, plus the overlap inflation factor — so a window count is never mistaken for evidence. |
| `rs/baselines.py` | The two non-neural references: a joint-block bootstrap and a GJR-GARCH composite, both emitting the generator's path shape so one evaluation serves all three. |
| `rs/protocol.py` | The frozen evaluation protocol — split, metric definitions, hard/soft rules, acceptance bands, versioned and hashed. |
| `rs/train.py` | TCN-GAN: architecture, deterministic seeding, WGAN-GP training on the training split only, checkpointing, raw path export with provenance. |
| `score_run.py` | Scores a run under v1 — raw first, then filtered — beside real data and both baselines. |
| `train_run.py` | Training entry point. Loads only the training split; the same call the Colab notebook makes. |
| `rs/plots.py` | The demo figures. Validated categorical palette, one axis per panel, identity never carried by colour alone. |
| `colab/train_tcn_gan.ipynb` | A launcher. Nothing a result depends on is defined in it. |
| `calibrate.py` | Measures the real market and sets the filter's thresholds from it. |
| `run_smoke.py` | Proves the pipeline holds together with no data subscription. |

## What calibration found

Run against 6 real cached cycles spanning 2023–2026:

- **The strike window is ±2.1% of spot**, not the ±10% assumed as a default.
  Dhan's `rollingoption` endpoint returns ATM±10 strikes, so the smile is fitted
  over a narrow span and extrapolated far outside it. The flattening point has
  to match the real window or the wing rules are meaningless.
- **0.26% of cached strike rows are impossible** — strikes up to 6× spot, in
  4.8% of all minutes. The feature fit already excludes them by moneyness, but
  anything scanning the raw chain does not. See the note below.
- **Overnight gaps were polluting everything, and 99% of windows contained one.**
  Windows were sliced from a cycle's concatenated minutes, so they crossed
  session boundaries, and the overnight gap sat in the series as though it were
  a minute of trading. It is about ten times the median minute move, and the
  largest gap in a cycle exceeds the largest genuine intraday move. Confining
  windows to one session and dropping each session's first return cut pooled
  excess kurtosis from **123 to 10.5** and the largest "one-minute" move from
  **1.76% to 0.54%**. Every statistic the contaminated version produced looked
  plausible — fat tails are exactly what the literature says to expect — which
  is why this is the most useful thing calibration has caught so far.
- **The leverage effect is real in aggregate, unreliable per path.** Across 111
  real sessions it averages **−0.296** with a standard deviation of 0.195, and
  **89.2%** have the right sign. Pooled across a whole cycle it weakens to
  −0.10, so the number depends on the path length it is measured at — which
  means the generator's path length has to be fixed before the target is.

That last one was a design problem, not a tuning problem, and it is now
resolved: the leverage effect is judged across a **cohort** rather than per path.
`AxiomConfig.leverage_mode` defaults to `"off"` and `cohort_leverage()` reports
the batch mean, its spread, and the share of paths with the right sign. Measured
across 111 real daily paths the mean is **−0.296** with 89.2% negative, which is
the number a generated batch has to reproduce. The spread is reported alongside
the mean on purpose: a generator that hit the average by pinning every path to
it would have destroyed the variation real markets show.

### Where the rejection rate stands

| Stage | Real-data rejection |
| --- | --- |
| First run, thresholds guessed | 100% |
| Strike screen, window measured at ±2.1% | 55% |
| Leverage moved to cohort level, limits from measurement | 8% |
| Overnight gaps removed, both measurement paths made consistent | 8.1% |
| Wing judged in total variance, not volatility | **4.5%** |

Four and a half percent, from a filter that originally rejected everything. What
remains is three sessions on kurtosis and two on the wing, and the honest move is
to stop here rather than keep loosening thresholds to chase zero — that is the
temptation a frozen evaluation protocol exists to remove.

### What SVI actually bought, and what it didn't

`rs/svi.py` implements raw SVI, and the guarantees are real: wings linear in k by
construction, Lee's bound reduced to a parameter check `b(1+|rho|) <= 2`,
volatility positive everywhere with no clamp. Measured against 618 real minutes,
though, it buys less than expected:

| at k = +0.10 | quadratic | SVI |
| --- | --- | --- |
| fit RMSE (iv) | 0.00409 | 0.00406 |
| p99 of extrapolated iv | 3.82 | 1.61 |
| above 200% vol | 17 of 618 | 5 of 618 |
| median step per minute | 0.0150 | 0.0188 |

Identical fit quality, two thirds less blow-up, slightly *jumpier*. A ±2.1%
window carries no information about a ±10% wing, and no parameterisation invents
it — so `fit_svi` takes a `wing_cap` and the wing is imposed at a stated level
rather than fitted.

Except that capping the wing turned out to change almost nothing, which killed
that diagnosis. The 5 remaining absurd values all sat in the **final 35–85
minutes before expiry**, and total variance across those same minutes was
perfectly well behaved — median 0.0012, max 0.0061. The explosion was entirely
`iv = sqrt(w / tau)` dividing by a near-zero tau.

So the filter was checking the wrong quantity. Implied volatility is an unstable
*rendering* near expiry; total variance is the stable thing, and it is what SVI
models anyway. The wing rule now works in variance space and the volatility
bands are skipped below a tau floor of 5e-4 years, which keeps 97% of real
minutes. That single change did more than the entire SVI switch: 8.1% → 4.5%.

### The privacy record is one session

Fixing the window boundaries settled a definition that was previously ambiguous
in two places at once: the design doc said member and non-member *days*, while
the code tagged membership per *cycle*. Those are different units, and DP-SGD
protecting one while the membership attack tests the other would have been a
methodological hole rather than a bug — nothing would have crashed.

Now every window derives from exactly one session, so a session is wholly in the
training set or wholly out. `test_dataset.py` asserts it.

### How much data is there, really

Measured across all 37 cycles — 702 sessions, 259,332 minutes:

| functional | n | integrated autocorrelation time | effective sample size |
| --- | --- | --- | --- |
| returns | 258,630 | 1.0 | 258,630 |
| **\|returns\|** | 258,630 | **190.2** | **1,360** |
| squared returns | 258,630 | 68.9 | 3,755 |

At a 300-minute window and 30-minute stride those minutes give 8,635 training
windows, but only **862 independent stretches** — a 10x inflation that is
bookkeeping, not information.

**The figure to quote is ~1,360.** Returns are white, so their effective sample
size is nearly the raw minute count: a flattering answer to the wrong question,
since the generator is learning volatility dynamics rather than the return
series. Volatility magnitudes carry an autocorrelation time of 190 minutes, and
that is what limits the dataset. Note it also sits well above the 37 that a
cycle-level view implies — both the window count and "you have 37 observations"
are wrong, in opposite directions.

There is a design consequence, and it is not comfortable. Volatility's memory is
~190 minutes while a session caps a window at ~350, so **each training window
contains fewer than two independent volatility observations.** A model cannot
learn much about multi-regime volatility *dynamics* from that. The options are
to accept that the generator learns within-session volatility shape rather than
regime transitions, or to allow multi-session windows with the overnight gap
carried as its own input channel instead of being dropped. The second is the
principled fix and it is a design decision, not a patch — unresolved.

### What the baselines settle before the generator exists

> **Superseded by protocol v2** (top of this file): the long-memory rows below use the withdrawn v1 metric.

399 real windows from 141 sessions, every metric from the same code:

| | kurtosis | clustering | acf \|r\| lag 1 | leverage | right sign | memory (tau) |
| --- | --- | --- | --- | --- | --- | --- |
| real | 9.10 | 0.174 | 0.220 | −0.340 | 93% | **246.9** |
| block bootstrap | 7.97 | 0.154 | 0.204 | −0.279 | 95% | 9.2 |
| GJR-GARCH composite | 4.62 | 0.116 | 0.128 | −0.000 | 50% | 12.6 |

The bootstrap had to be fixed to be worth anything. Drawing each channel's
blocks independently reproduced marginals, clustering and fat tails almost
perfectly while flattening the leverage correlation to exactly **zero** — a
failure invisible in every univariate metric. Joint block draws restored it to
−0.279. `test_baselines.py` has a dedicated test for this, because the first
version passed every other test it had.

**Long-memory persistence is what neither reference can reach**, and it is the
pre-registered metric the generator has to hit:

| bootstrap block | 30 | 60 | 120 | 200 | 299 (= window) | real |
| --- | --- | --- | --- | --- | --- | --- |
| tau of \|returns\| | 5.3 | 9.2 | 14.3 | 19.5 | 26.6 | **246.9** |

Monotonic in block length, and still 9x short at block = window length, where it
is resampling whole real windows and supplying no augmentation at all. The limit
is structural: a bootstrap's memory is bounded by its block length, and real
volatility memory (247 minutes) is nearly as long as the window (300). This is
the same fact the effective-sample-size work found from the other direction.

Falsifiable in the right direction: if the generator also lands near 25, the deep
model has not earned its place, and that is the result.

One qualification on the GARCH row — its zero leverage is partly structural. Its
conditional variance at a minute depends on returns up to the *previous* minute,
while real implied volatility reacts within the same minute. That is a property
of the model class, not a bad fit.

### The frozen protocol (v1)

> **Superseded by protocol v2** (top of this file). Kept because v1 results remain valid under v1.

`rs/protocol.py` declares how a generator is judged, before any generator
exists. Version `v1`, SHA-256 `f70ed659…`, recorded with every result. Editing
the spec changes the hash and fails a test — not to make it immutable, but to
force a version bump with a documented reason, keeping the old results valid
under the old version.

The split is **chronological by cycle**: 29 train, 1 buffer discarded, 7
evaluation. Time is the right axis because the project's own documented failure
was an out-of-sample failure in time. Splitting by window instead would let
overlapping windows straddle the boundary and leak directly.

Catching that mattered. The earlier reference numbers were **in-sample** —
baselines fitted and scored on the same windows. Recomputed on the evaluation
split, τ_int is **162.5**, not the 246.9 reported before; the old figure had
inherited regime heterogeneity from pooling 2023–2026.

Both classical references fail v1 out of sample:

| | kurtosis | acf \|r\| lag 1 | clustering | leverage | right sign | tau | raw rej |
| --- | --- | --- | --- | --- | --- | --- | --- |
| real (eval) | 4.40 | 0.193 | 0.128 | −0.279 | 93% | **162.5** | — |
| block bootstrap | **12.61** | 0.225 | 0.175 | −0.261 | 93% | **10.0** | 0.5% |
| GJR-GARCH composite | 4.24 | 0.108 | 0.101 | **−0.001** | 49% | **8.3** | 0.0% |

They fail for different reasons, which is more informative than a single
verdict. The bootstrap **overshoots kurtosis by 2.9x** — it reproduces the
turbulent 2023–25 training period and cannot track a calmer evaluation period,
a failure in-sample evaluation hid entirely. GARCH loses the leverage effect.
Both miss long memory by more than an order of magnitude against a declared
target of 81.3 (half of reference).

Acceptance requires **every band simultaneously**. Long memory is the
discriminator against the baselines, not the definition of fidelity: a
generator that hit tau while destroying leverage or inventing tails has not
succeeded, and `test_protocol.py` asserts that.

Writing the protocol also surfaced a bug in itself — `compare(reference,
reference)` failed, because the min-ratio bands required a positive reference
and inverted on a non-positive one. A protocol that mis-scores its own
reference is broken, so that has its own test now.

### Training

```bash
python3 -m unittest tests.test_train     # CPU smoke test, no GPU
python3 score_run.py out/runs/raw_tcn_gan_seed7.npz
```

The receptive field is load-bearing, not conventional. Long memory is the
pre-registered discriminating metric, and a network that cannot see 162 minutes
at once cannot reproduce 162 minutes of memory — so the dilation stack reaches
**1021 steps against a 300-step window**, and `train()` refuses to start if it
does not span. That is the architectural reason a sequence model *could* beat a
bootstrap whose memory is capped by its block length.

Everything the generator may know is enumerated in `TrainConfig`, because
leakage in a generative model is invisible after the fact:

| | |
| --- | --- |
| generated | `log_return`, `d_log_iv`, `slope`, `curvature` |
| conditioning | regime one-hot, tau schedule, starting log volatility |
| never supplied | future path information, evaluation-split statistics, filter decisions, any statistic of the path being generated |

Time to expiry is conditioning for the same reason the bootstrap takes a real
tau schedule: the clock is not a random variable. Normalisation statistics come
from the training split only.

Measured on the real data, CPU: **295s/epoch**, so 50 epochs is about four
hours. That is the case for the GPU — not this one run, but the ablation matrix
and the DP-SGD arms, which are five-plus runs at several privacy budgets.

**The loop works end to end, and the dry run is a useful negative control.** An
essentially untrained generator scores: 90% raw rejection, tau 1.0 against 162.5,
leverage +0.31 against −0.28, every band failed. Filtering moves kurtosis from
−0.65 to −0.68 — i.e. **the filter cannot rescue a bad generator**, which is the
property that makes the raw-before-filtered rule meaningful rather than
ceremonial.

### What the first demo figure already shows

> **Reading withdrawn under v2:** the block-joins effect is real and visible, but it is not "τ = 10 against a real 163" — that comparison used the v1 metric.

`rs/plots.py` renders real sessions against each model's, four panels per row,
indexed to 100. The block bootstrap gives itself away immediately: **flat
plateaus and vertical jumps at block joins**, where a resampled block ends and
another begins. Real sessions never do that, and GARCH does not either — it errs
the other way, too smooth.

That is the long-memory result made visible. The bootstrap's memory breaks at
its block boundary, which is exactly what tau = 10 against a real 163 means, and
an audience reads it in one second without being told what an autocorrelation
time is. It is the strongest argument available for why summary statistics alone
are not enough to judge a generator.

## Note for the backtester

`MarketSnapshot.nearest_by_premium` scans the whole chain, and 4.8% of cached
minutes contain a strike that is not a real contract. A strategy selecting a
strike by premium could select one of those. Worth a guard in the engine, or a
cleaning pass over the cache — this repo screens them, the backtester does not.
