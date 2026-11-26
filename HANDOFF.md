# RegimeSynth — session handoff

Context transfer for a fresh chat. Written 2026-10-12, updated 2026-11-12
(protocol v2, the 2020 dataset, the memorization test, demo screens 3–5).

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

**Deadline: ten weeks is a ceiling, not a target.** Started mid-September 2026,
so the end is roughly late November 2026.

- Code: `~/regimesynth` (git, 226 tests passing — `python3 -m unittest discover -s tests`)
- Engine it builds on: `~/banknifty-backtest` (bootstrapped onto `sys.path` by
  `rs/__init__.py` via `RS_ENGINE_DIR`; never modified)
- Design doc: https://claude.ai/code/artifact/fb330de5-813c-4497-9022-218719f4f86c
  — three tabs: **RegimeSynth** (spec), **In plain language** (non-expert
  explainer), **Hostile rubric** (14 grading criteria with a status dropdown)

---

## 2. Current state

| Part | Module | Status |
|---|---|---|
| Data loader (contract-wise CSV) | `rs/ctp.py` | done; front-month featurisation added |
| 2020 features, cached | `featurize_ctp.py` → `out/features_ctp/` | done (1.4 min) |
| Features (smile fit → 4 numbers) | `rs/features.py` | done |
| SVI slice | `rs/svi.py` | done, **not wired in — cut** |
| Windows + regime labels | `rs/dataset.py` | done; one regime rule across splits, gap splitting |
| Axiomatic filter | `rs/axioms.py` | done; v2 hard/soft split (§3) |
| Metrics / stylized facts | `rs/metrics.py` | done |
| Effective sample size | `rs/ess.py` | done |
| Baselines (bootstrap, GARCH) | `rs/baselines.py` | done; conditioned sampling for v2 |
| Protocol v1 | `rs/protocol.py` | frozen, kept, results still verifiable |
| **Protocol v2** | `rs/protocol.py` | **frozen at `f0de452`, sha256 `311361ec…`** (§5) |
| Build + freeze v2 inputs | `build_v2.py` | done; `out/manifest_v2.json` |
| Evaluate under v2 | `evaluate_v2.py` | done for both datasets |
| Memorization test | `rs/memorization.py` | done, with positive control |
| Sealed holdout | `seal.py` | **opened once 2026-11-26**: generator 0/8 bands failed (bootstrap 4, GARCH 5) |
| TCN-GAN | `rs/train.py` | run 2 and the 2020 model both scored under v2 |
| Demo figures | `rs/plots.py`, `make_figures.py` | all 5 screens + 3 supporting figures |
| DP-SGD ablation | — | **cut** |
| Ablation matrix | — | **cut** |
| SyntheticFeed → backtester | — | **cut** (not blocked: 2020 data is fixed-contract) |

```bash
python3 -m unittest discover -s tests        # 237 tests, ~15 s
python3 featurize_ctp.py "/Users/ktapas/Downloads/2020 jan to jun"   # once
python3 build_v2.py                          # windows + frozen references (~7 min)
python3 train_run.py --updates 1100 --windows out/windows_train_v2_nifty_2020.npz \
    --out out/runs_v2/nifty_2020 --no-generate              # ~4 h CPU
python3 evaluate_v2.py --dataset bnf_2023 --checkpoint out/runs/tcn_gan_seed7.pt --label gan_run2
python3 evaluate_v2.py --dataset nifty_2020 --checkpoint out/runs_v2/nifty_2020/tcn_gan_seed7.pt --label gan_2020
python3 diagnose_2020.py                     # what drives the 2020 memorization flag
python3 drift_by_condition.py                # drift by regime x days to expiry, both models
python3 make_figures.py                      # every figure, from saved results only
python3 seal.py status                       # the June 2020 seal: OPENED 2026-11-26, cannot rerun
```

## 3. Findings that cost real time — do not re-derive or undo

**GAN run 2 drifts with time to expiry** (found 2026-11-12 while stress-testing).
Uncorrected: −8.6e-5 per minute on windows within ~2 days of expiry (≈ −2.6% per
300 minutes), slightly positive far from expiry; real ≈ 0 everywhere. Over
eval windows: mean −0.637% vs real −0.006%, 73% negative vs 50%. Protocol v2
missed it because every band demeans. `rs/calibration.py` removes the
tau-binned mean (fitted on TRAINING conditions only) → −0.008% on eval, and is
applied by default in the stress test and API. **Residual, not fixed: generated
windows still trend ~1.9× as much as real (sd 0.81% vs 0.41%).** Real fix =
retrain with a drift / cumulative-return penalty (not done; ask the user).
The 2020 model drifts the other way (up, +2.5% per 300 min). And the
calibration fixes only the AVERAGE: drift also depends on regime
(`drift_by_condition.py`): after correction a BankNifty "normal" API expiry day
averages +1.30%, a 2020 "stressed" one +3.67%. The API now returns a
`drift_check` with every response (warns when |mean| > 0.5 × sd).
**Colab:** `colab/train_tcn_gan.ipynb` is v1-era (loads windows_train_v1, no
mid-run saves). Not needed: see the M1 GPU note below.

**M1 GPU (`--device mps`), measured 2026-11-16:** 2.3 s per generator update
against 11.8 s on CPU (5.1x; ~42 min per 1,100-update model instead of ~3.6 h).
It first gave a WRONG gradient penalty (0.94 against CPU 0.028): on torch 2.8's
mps backend a `Linear` with one output returns an input gradient ~4x too small
once the batch is 16 or more, and the critic's head is exactly that layer.
Forward values are right, so nothing looks broken. The head is now written as a
weighted sum (same arithmetic, same parameters, old checkpoints unchanged) and a
test fails if the bug comes back. After the fix, one training step agrees with
CPU to 2e-5. Runs on mps are not bit-identical to CPU runs (different random
streams), so a seed reproduces only on the same device.

**Drift-penalty retrain: decided 2026-11-16, BEFORE training.**
- *What changes:* only the drift penalty (`rs.train.drift_penalty`, weight 1)
  plus 3,000 scenario-API conditions it also acts on (`train_run.api_conditions`:
  full 374-min sessions, any regime, 0-30 days to expiry, evenly over the four
  expiry bands). Same data, seed 7, 1,100 generator updates, same architecture.
  Target zero mean per regime x expiry-band cell: real training windows agree
  (`drift_by_condition.py`, training table: BankNifty every cell |t| < 1; 2020
  one cell of 3 sessions at |t| > 2). The pairwise form means the generator
  cannot meet it by shrinking volatility.
- *Weight 1 is not tuned* on any evaluation data. If drift is not fixed, a
  heavier weight may be tried, judged only on API-condition drift (no evaluation
  windows), and declared as a second run.
- *Output:* `out/runs_drift/{bnf_2023,nifty_2020}/`, on mps.
- *Adoption rule, per dataset.* The retrained model replaces the current one
  only if all three hold:
  (a) its worst API cell |mean session return| / sd, **uncalibrated**, is below
  the current model's worst cell **after** calibration (BankNifty 2.88, normal
  expiry day; 2020 6.26, calm 25 days), from `drift_by_condition.py` (200
  sessions per cell, seed 3);
  (b) protocol v2 bands failed do not increase (BankNifty <= 1, 2020 = 0);
  (c) the memorization verdict does not get worse (BankNifty inconclusive,
  2020 flagged).
  "Drift fixed" is claimed only if every one of the 12 API cells is <= 0.5
  uncalibrated (the `drift_check` threshold). Otherwise the current model and
  its calibration stay, and the retrain is reported as an ablation.
- The June 2020 seal stays closed; it would test whichever 2020 model this rule
  picks.

**Outcome (scored 2026-11-24): neither retrain adopted; current models stay.**

| | BankNifty current | BankNifty retrain | 2020 current | 2020 retrain |
|---|---|---|---|---|
| (a) worst API cell, uncorrected (current: corrected) | 2.88 | **0.29** pass | 6.26 | **1.29** pass |
| API cells over 0.5, uncorrected | 11/12 | 0/12 | 12/12 | 4/12 |
| (b) protocol v2 bands failed | 1 | **5** fail | 0 | **2** fail |
| acf of abs(r), lag 1 (real 0.193 / 0.131) | 0.282 | 0.016 | 0.170 | 0.080 |
| (c) memorization | inconclusive | inconclusive | flagged (6.7%) | flagged (10.3%) |
| discriminative / predictive | 0.37 / 1.18x | 0.27 / 1.28x | 0.23 / 1.13x | 0.37 / 1.35x |

The penalty fixes drift (BankNifty completely, uncorrected) but the generator
loses volatility clustering: acf of |r|, clustering gap and within-window
memory all collapse. Critic loss at the end of training was already a hint
(2020 -7.8 vs -3.5; BankNifty -10.2 vs -7.2). The post-hoc correction makes the
retrains WORSE on API conditions (BankNifty 0.29 → 0.81, 2020 1.29 → 3.90): it
is fitted on training conditions, which the penalised models already match.
Not tried: a lighter weight. Choosing one now would be tuned on the evaluation
windows that showed the fidelity loss, so it would have to be declared post hoc.
Files: `out/runs_drift/`, `out/*_drift.json`.

**GARCH baseline was not reproducible (found 2026-11-24, FIXED 2026-11-26,
fb671ac).** `GarchComposite`
seeds its own draws, but `arch`'s `simulate()` uses the library's unseeded
generator, so every evaluate_v2 run gives different GARCH paths (BankNifty
excess kurtosis 18.72 in the committed result, 106.13 on re-run; bands failed
3 vs 5). The bootstrap and generator reproduce exactly. Re-scoring overwrote
`out/runs_v2/*/garch.npz` (git-ignored), so the committed GARCH rows no longer
match the files on disk. Fixed by giving the distribution the seeded generator
(`GarchComposite._draw_innovations_from`, `arch` 7.2 `StudentsT(seed=...)`); a
seed now reproduces (two tests). Re-scored evaluate_v2 + ml_scores (current and
retrain, both datasets), stress test and overfit check: every changed number is
a GARCH entry. New GARCH values: BankNifty kurtosis 17.76, bands failed 4 (was
3: persistence 7.57 now fails), discriminative 0.44, stress mean -Rs 6,171,
VaR95 Rs 21,538, ES95 Rs 29,858; NIFTY 2020 kurtosis 12.48, bands failed 5
(unchanged). v1-era GARCH rows in README's v1 sections predate the fix and are
kept as historical; they will not reproduce exactly.


**v1's long-memory metric measured how windows were stacked, not the market.**
τ_int of |returns| was computed on all evaluation windows concatenated in date
order. On real data alone, no model involved: 162.5 that way, 59.2 with one
window per session, 22.0 with the order shuffled, **3.65 inside each window**.
Synthetic data with *no memory at all* (a level per session, i.i.d. inside)
scores **186.3** on the v1 metric. Two mechanisms: adjacent windows overlap 90%
(stride 30, length 300), and adjacent sessions share a volatility level, which
the frozen scope (within-session generator) excludes anyway. So GAN run 2's
"τ_int collapse" was never a model failure, the **segment-pooling fix proposed
for it was never needed and was not built**, and the v1 claim that "no
resampling method can reach long memory" is withdrawn. Found by measuring before
spending a 4-hour training run on the proposed fix. `out/measurement_artifact.json`.

**Two of the six "hard" rules were calibrated habits.** `load_config()` set the
hard IV band to BankNifty 2023–25's p1–p99 widened 1.5× = **[6.5%, 52%]**, and
wing variance was capped at ~8× the largest value seen then. Real March 2020 IV
was 80–105%, so the filter rejected **14.2% of genuine 2020 training windows** —
it called the COVID crash a hallucination. That is exactly the
novel-versus-impossible confusion the hard/soft split exists to prevent. v2
enforces fixed bounds written into the spec (IV in [2%, 200%]; wings finite and
positive) and keeps the calibrated bands as soft rules `iv_typical` /
`wing_typical`. Real 2020 hard rejection: 14.2% → **0.0%**. This is the
"carry the constraints to a second market" test from the design doc, run for
real: it found the rules that were not laws.

**v1 regime labels meant different things in train and eval.** Terciles were
fitted separately per split, so "stressed" in evaluation was calmer than
"normal" in training. Under training thresholds **258 of 390** evaluation
windows change label; the 2025–26 evaluation period is 340 calm / 47 normal /
3 stressed.

**v1 conditioned generation on training windows and compared with evaluation
windows** — a different period. v2 conditions each generated path on one
evaluation window (regime, tau schedule, starting volatility), and baselines get
the same three things.

**A two-sided proportion band collapses at 100%.** The 2020 evaluation reference
has leverage negative in 100% of windows; `2·√(2p(1−p)/n)` is then zero and a
generator at 97% would fail. Laplace-smoothed. Found before any 2020 model existed.

**The memorization positive control has teeth — it failed on BankNifty.** The
copier's AUC was 0.846 < 0.90 because 2,000 copies drawn from 1,450 members
cover only 75% of them. By the pre-registered rule the BankNifty memorization
result is **not readable**, and it is reported that way. Also: the spec said
later-period non-members bias the test *towards* finding memorization; measured,
it is the opposite (members sit farther from generated output, AUC 0.35). The
same-period 2020 design is the one that counts.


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

### Under protocol v2 — bnf_2023 (GAN run 2, the v1 checkpoint, rescored)

| | real (eval) | bootstrap | GARCH | **GAN run 2** |
|---|---|---|---|---|
| excess kurtosis | 4.40 | 20.75 ✗ | 17.76 ✗ | **6.06** ✓ |
| acf \|r\| lag 1 | 0.193 | 0.245 | 0.175 | **0.282** ✓ |
| clustering gap | 0.128 | 0.183 | 0.167 | **0.163** ✓ |
| leverage mean | −0.279 | −0.277 | 0.000 ✗ | **−0.293** ✓ |
| share negative | 93.1% | 95.6% | 51.3% ✗ | **98.7%** ✓ |
| τ_int within a session | 3.65 | 7.58 ✗ | 7.57 ✗ | **4.10** ✓ |
| level spread between sessions | 0.224 | 0.212 | 0.206 | **0.110 ✗** (ratio 0.49, floor 0.50) |
| raw hard-rule violations | — | 0.5% | 1.0% | **0.0%** |
| bands failed | | 2 | 4 | **1** |

The GAN's one failure is real and has a second symptom: it barely responds to
the regime it is asked for. Mean |r| calm → normal: real +23%, GAN +8%
(`regime_response_bnf_2023.png`; only 3 stressed windows, so ignore that column).
It reproduces the *shape* of volatility well and does not vary the *level*
enough with its conditioning. Not fixed — reported.

Untrained generator under v2 rules: **84%** raw violations (39 butterfly
arbitrages, 3 impossible IVs) → trained **0.0%**. (v1 said 90%; the difference is
the calibrated wing cap, now soft.)

### nifty_2020 — trained and scored (2026-11-12)

183 member windows / 61 sessions, 550 epochs = 1,100 updates (matching run 2),
215 min on CPU. Scored once on May 2020 (11 sessions, 33 windows),
`out/eval_v2_nifty_2020.json`:
- **0 of 8 bands failed** (bootstrap 4, GARCH 5); 0 of 33 raw paths impossible.
- **Memorization FLAGGED** by the pre-registered rule: copy rate 6.7% > 5%
  (membership AUC 0.44, control caught at 100% / 1.00). `diagnose_2020.py` shows
  the evidence for copying is weak (session-matched: training 2.7% [0–6.7%] vs
  never-seen 0.75%; flags concentrate in quiet "normal" windows; never-seen
  conditioning flags more than member conditioning) — but the flag stands.
  Yardstick = 1st percentile of 45 held-out windows ≈ their minimum.
- Regime response matches real (stressed/calm 6.15 vs 6.23, on never-seen
  sessions; the May eval holds no calm window, so the protocol ratio is NaN).
- Discriminative 0.23 ± 0.18 (unreadable on 33 windows), predictive 1.13×.
- **Drifts UP** (+2.5% per 300 min on eval windows); calibration
  `out/runs_v2/nifty_2020/drift_calibration.json` → +0.01%; spread matches real.
- No stress test / overfit check: 6 monthly expiries only.
- **Seal opened 2026-11-26** (user's go, after the retrain was rejected): June,
  18 sessions / 52 windows, generator **0 of 8 bands failed**, bootstrap 4, GARCH 5.
  Narrow passes: clustering gap 0.065 (floor 0.060), τ within 2.66 (floor 2.28).
  No calm session in June, so no regime response. `out/sealed/opened.json`.

### History (v1)

Run 1 → run 2 fixes, both found by measurement: the generator ended in
`3.0 * tanh(...)`, capping every tail (kurtosis 0.34 vs 4.40) — now linear; the
critic ended in `h.mean(dim=2)`, blind to clustering (acf 0.022 vs 0.193) — now
pools mean/std/min/max. v1 scores are in `out/runs/raw_tcn_gan_seed7_score.json`.

---

## 5. Protocols — v1 kept, v2 current

**v2: `PROTOCOL_VERSION = "v2"`, sha256
`311361ec662ade7f5a25b75ddef735f46979962a784327c3109db8fa042f0d70`, frozen at
commit `f0de452` before the 2020 model existed.** v1 (`f70ed659…`) is kept
byte-identical in `SPEC_V1`; both hashes are pinned by tests. Every change and
its reason is listed in `SPEC_V2["changes_from_v1"]` — read that, it is short.

- **Two datasets.** `bnf_2023`: v1's split unchanged, training windows
  bit-identical to v1, eval relabelled. `nifty_2020`: train 2019-12-27..2020-04-30
  (every 5th session held out as a same-period non-member), buffer May 1–8, eval
  May 9–28, **sealed** May 29–Jun 25.
- **Bands** (all must hold): kurtosis ratio [0.5, 2]; acf |r| ±0.10; clustering
  ≥ 0.6×; leverage ±0.15; share negative ≥ 0.75 and within 2 SE (Laplace);
  τ_int_within ratio [0.5, 2]; level_dispersion ratio [0.5, 2]; raw rejection < 5%.
- **Honest caveat on v2:** its new metrics were defined after GAN run 2's
  values on them were seen during the diagnosis. The derivation (order
  invariance) does not depend on those values, but the **2020 run is the first
  result produced under a protocol frozen before training**, and the sealed June
  set is the only number nothing was tuned against.
- **Memorization** (pre-registered): copy rate and membership AUC in the
  generator's own scaled representation; flagged if copy rate > 0.05 or AUC >
  0.60; unreadable unless a copier (members + 10% noise) is caught with copy
  rate ≥ 0.5 **and** AUC ≥ 0.9.
- **The seal:** `out/sealed/windows_sealed_v2_nifty_2020.npz`, SHA-256 in the
  manifest. `seal.py open` verifies the hash, scores the final model and both
  baselines, records commit / clean-tree / checkpoint hash / time in
  `out/sealed/opened.json`, and refuses to run again. **Opened 2026-11-26** at
  commit 7419188, clean tree, checkpoint `out/runs_v2/nifty_2020/tcn_gan_seed7.pt`
  (sha256 a954d360...). Do not try to reopen or re-score it.

Files: `out/reference_v2_{bnf_2023,nifty_2020}.json`, `out/manifest_v2.json`,
`out/eval_v2_<dataset>.json`. v1: `out/reference_v1.json`,
`out/baseline_protocol_v1.json`, `score_run.py` (pinned to v1).

**Do not tune anything against evaluation results.** That is what the freeze
exists to prevent.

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
- **Built (v2).** Six monthly contracts, front-month sessions only. ~370 of 374
  minutes per session survive featurisation; ATM IV median 0.12 in January →
  0.46 in April. March 2020 has circuit-breaker halts (a 173-minute gap inside
  one session), so v2 splits sessions at gaps over 5 minutes and drops the
  return across the gap. Windows: 183 train members, 45 non-members, 33 eval,
  52 sealed.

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

1. **Drift-penalty retrain: done, rejected by the rule** (section 3). Current
   models and the correction stay. GARCH reproducibility fixed and re-scored.
2. **Seal: opened 2026-11-26**, generator passed all 8 bands (section 4).
3. **Data:** the pre-stated rule ("buy 2020 H2, ₹500, if the 2020 memorization
   test flags or the model scores clearly worse") was met; **the user is buying
   2020 H2 (said 2026-11-26).** Use it as extra never-seen sessions for the
   memorization test, not to retrain (deadline). Caveat to state: H2 sessions
   are a later period, not same-period like the current 15 held-out sessions,
   so they test copying less cleanly (the BankNifty test, with later-period
   non-members, was inconclusive). Raw vendor data stays local (NDA habit).
4. Final presentation — the deck is updated around v2; check the user's final
   presentation length (the proposal round was 5–7 minutes).

**Built 2026-11-12 (the "market scenario generator" spec, items 1–5):**
- Strangle stress test on generated markets via QuantLab's unmodified executor
  (`rs/scenario_feed.py`, `rs/stress.py`, `stress_run.py`): 33 real BankNifty
  expiry days vs 660 generated per source. Results in `out/stress_bnf_2023.json`;
  no source matches history's P&L distribution (KS p < 0.01).
- DSR + PBO (`rs/overfit.py`, `overfit_run.py`): history's best variant DSR 0.93,
  PBO 0.50; your spec ranks 19/25.
- Discriminative / predictive scores (`rs/ml_scores.py`): 0.37 / 1.18× for the GAN.
- Drift monitor (`rs/drift.py`, `drift_run.py`); model card `MODEL_CARD.md`.
- Scenario API (`rs/scenarios.py`, `scenario_api.py`, stdlib HTTP).
- Dashboard "RegimeSynth Risk Desk": https://claude.ai/artifact/NN9gh5WjTRk9uS9uaeQ16N
  — fed by `export_dashboard.py` → `out/dashboard/*.csv`, uploaded as fixed files.
  Re-export and re-upload after any rerun.

**Cut, deliberately — say so on a slide rather than going quiet:** DP-SGD
ablation; ablation matrix; SVI in the generator output; segment-wise critic
pooling (unneeded, §3); the Deribit fork (the 2020 crash already did that job);
SyntheticFeed → backtester. Note the last one is **not blocked**: the 2020 CSVs
are one contract per file (fixed-contract data). It is cut for time only, and it
is the most explainable demo if time ever allows.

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

- that volatility has a **162-minute memory**, or that long memory separates the
  GAN from the baselines (v1 artefact, §3)
- that the generator is **not memorizing** on BankNifty (inconclusive by the
  pre-registered rule, §3)
- anything about **differential privacy** (not built)
- that the generator **responds well to its conditioning** (it under-responds, §4)

Effective sample size is **~1,360** (|returns|, τ_int 190 over the full Dhan
set) — not 8,635 windows, and not 37 cycles. Quote it as an estimate under a
stated methodology, not a count of independent examples. Note that this figure
is a dataset-level estimate on one continuous series (it includes genuine
day-to-day persistence); it is not the withdrawn window-pooled metric.
