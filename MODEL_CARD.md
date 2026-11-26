# Model card — RegimeSynth TCN-GAN

Format after Mitchell et al., "Model Cards for Model Reporting" (FAT* 2019).
Every number below is produced by a committed script from a committed result
file; the file is named beside each table.

## Model details

| | |
|---|---|
| Model | Conditional temporal-convolutional GAN, WGAN-GP (5 critic steps per generator step, gradient penalty 10) |
| Generates | One trading session, minute by minute: index log return, change in log ATM implied volatility, smile slope, smile curvature |
| Conditioned on | Regime label (calm / normal / stressed, from the previous session's realised volatility), the time-to-expiry clock, the opening ATM volatility |
| Architecture | 8 dilated residual blocks per network (dilations 1–128, kernel 3), receptive field 1,021 minutes; 32-dimensional noise per minute; critic pools mean, sd, min and max over time |
| Versions | **BankNifty model**: GAN run 2, trained 2026-10-08 at commit `6db0520`, 1,100 generator updates. **NIFTY 2020 model**: trained 2026-11-12 at commit `04e287b`, 1,100 generator updates (550 epochs, 215 minutes on CPU); results in the last section |
| Owner | Tapas Kammula, BITS Pilani Dubai Campus — Generative AI course project, 2026 |
| Code | `rs/train.py`; evaluated under protocol v2 (`rs/protocol.py`, sha256 `311361ec…`) |

## Intended use

- Generating **intraday** scenarios for stress-testing option strategies that
  open and close within one session — specifically expiry-day strategies such
  as `bn_expiry_day_strangle`.
- Research on measuring generative-model failures: the rate of impossible
  output (hallucination) and copying of training data (memorization).

## Out of scope

- **Anything spanning more than one session.** The model never learned how
  sessions follow one another; a monthly strangle cannot be tested with it.
- **Trading decisions or live use.** It is a stress-testing aid, not a forecast.
- **Calendar spreads or anything across expiries.** One expiry's smile per
  minute; no term structure, no calendar-arbitrage check.
- **Other underlyings** without retraining.
- **Privacy claims.** No differential privacy was implemented; see Memorization.
- **A "trending" regime.** Regimes are volatility levels only.

## Training data

| Model | Data | Period | Size |
|---|---|---|---|
| BankNifty | Dhan `rollingoption` 1-minute options cache, monthly contracts | 2023-01 → 2025-05 (29 cycles) | 507 sessions, 1,450 windows of 300 minutes |
| NIFTY 2020 | CloudTraderPro contract-wise 1-minute options; index recovered by put-call parity | 2019-12-27 → 2020-04-30 | 61 sessions (183 windows) used; every 5th session held out |

Each minute's smile is a quadratic fitted to out-of-the-money implied
volatilities within ±10% log-moneyness. Dhan's strike window is only ±2.1%, so
for the BankNifty model the wings are extrapolated. Overnight gaps and gaps over
5 minutes inside a session are removed rather than learned.

## Evaluation data

| | Period | Size | Status |
|---|---|---|---|
| BankNifty evaluation | 2025-07 → 2026-01 (7 cycles, 1 buffer cycle discarded) | 132 sessions, 390 windows | development set: scored repeatedly |
| NIFTY evaluation | 2020-05-09 → 2020-05-28 | 11 sessions, 33 windows | scored once |
| NIFTY sealed holdout | 2020-05-29 → 2020-06-25 | 18 sessions, 52 windows | hashed at freeze; **opened once, 2026-11-26** (`out/sealed/opened.json`) |

## Results — BankNifty model

**Fidelity under protocol v2** (`out/eval_v2_bnf_2023.json`). Same conditions
for every candidate.

| | Real | GAN | Bootstrap | GARCH |
|---|---|---|---|---|
| Excess kurtosis | 4.40 | 6.06 | 20.75 ✗ | 17.76 ✗ |
| acf \|r\| lag 1 | 0.193 | 0.282 | 0.245 | 0.175 |
| Leverage (return–volatility correlation) | −0.279 | −0.293 | −0.277 | 0.000 ✗ |
| Persistence inside a session (τ, minutes) | 3.65 | 4.10 | 7.58 ✗ | 7.57 ✗ |
| Volatility-level spread between sessions | 0.224 | 0.110 ✗ | 0.212 | 0.206 |
| Bands failed (of 8) | — | **1** | 2 | 4 |

**Hallucination** — share of raw output breaking a hard rule (butterfly
arbitrage, Lee's bound, volatility outside 2–200%, broken wings): untrained
generator 84%; trained **0 of 390**; bootstrap 0.5%; GARCH 1.0%.

**Learned scores** (`out/ml_scores_bnf_2023.json`, 5 seeds, split by session):

| | GAN | Bootstrap | GARCH |
|---|---|---|---|
| Discriminative (0 = indistinguishable, 0.5 = always told apart) | 0.37 ± 0.05 | 0.14 ± 0.06 | 0.44 ± 0.04 |
| Predictive (forecast error after training on it ÷ after training on real data) | 1.18 | 1.02 | 1.24 |

**Memorization** — inconclusive by the pre-registered rule: the positive
control (a generator that copies training data) was caught on copy rate (100%)
but scored AUC 0.85 against a required 0.90. The generator's own copy rate
was 0%.

**Strategy stress test** (`out/stress_bnf_2023.json`) — `bn_expiry_day_strangle`,
1 lot of 35, after costs and 1% slippage, 33 real expiry days against 660
generated days:

| | Mean P&L | Win rate | VaR 95 | ES 95 | Same distribution as history? |
|---|---|---|---|---|---|
| History | +₹1,207 | 48% | ₹6,211 | ₹8,875 | — |
| GAN, drift-calibrated | +₹8 | 30% | ₹3,872 | ₹5,570 | no (KS p 0.005) |
| Bootstrap | +₹3,476 | 73% | ₹4,037 | ₹6,610 | no (p 0.009) |
| GARCH | −₹6,171 | 14% | ₹21,538 | ₹29,858 | no (p < 0.001) |

**Backtest overfitting** (`out/overfit_bnf_2023.json`) — over 25 variants of
premium target and stop-loss: history's best (premium 200, stop 60%) survives
deflation (DSR 0.93) but the probability of backtest overfitting is 0.50, so the
choice between variants is not supported by 33 days; on generated days the same
variant ranks 18th of 25.

## Limitations and known defects

1. **Return drift.** Both models drift, in opposite directions. Uncorrected,
   the BankNifty model falls about 2.6% per 300 minutes near expiry; the NIFTY
   2020 model rises about 2.5% per 300 minutes almost everywhere. Real markets
   average about zero. The critic judges minute increments, where 0.002% a
   minute is invisible, and every protocol band subtracts the mean, so the
   protocol did not see it either. A post-hoc correction (`rs/calibration.py`),
   fitted on training data only, removes the **average** drift on evaluation
   windows (BankNifty −0.637% → −0.008%, real −0.006%; NIFTY 2020 +2.515% →
   +0.012%, real −0.335%). It is applied by default and labelled in every output.
2. **The correction fixes the average, not each condition** (`out/drift_by_condition.json`).
   The drift also depends on the regime asked for. On evaluation windows after
   correction, BankNifty "normal" windows average +0.75% (real +0.02%) and NIFTY
   2020 "stressed" windows −0.71% (real −0.27%). On full sessions requested
   through the scenario API it is larger: a BankNifty "normal" expiry day
   averages +1.30% (spread 0.45%), a NIFTY 2020 "stressed" expiry day +3.67%
   (spread 1.08%). The API reports this per request (`drift_check`). For
   BankNifty it also makes generated windows trend about 1.9× as much as real
   ones (window-return spread 0.81% against 0.41%), so expect a short-volatility
   strategy to look worse on generated days than it would in a real market; for
   NIFTY 2020 the spread matches (0.95% against 0.93%).
   **A drift penalty in training was tried and rejected** (2026-11-16, adoption
   rule fixed before training, HANDOFF.md section 3). It removes the drift:
   worst API cell, uncorrected, 5.47 → 0.29 spreads for BankNifty (all 12 cells
   within 0.5) and 17.35 → 1.29 for NIFTY 2020 (`out/drift_by_condition_drift.json`).
   But it costs volatility clustering, the property that separates the
   generator from the bootstrap: lag-1 autocorrelation of |returns| falls to
   0.016 for BankNifty (real 0.193, current model 0.282) and 0.080 for NIFTY
   2020 (real 0.131, current 0.170). Fidelity bands failed rise from 1 to 5 and
   from 0 to 2 (`out/eval_v2_*_drift.json`), so by the rule both current models
   and their correction stay. Drift and clustering trade off at this penalty
   weight; a lighter weight is untested.
3. **BankNifty model: weak response to the regime it is asked for.** (The NIFTY
   2020 model's response matches real data.) Calm → normal raises real
   volatility 23% and generated volatility 8%. The between-session level spread
   fails its band (ratio 0.49 against 0.50).
4. **BankNifty model: easily distinguished.** A small classifier tells generated sessions from
   real ones about 87% of the time.
5. **BankNifty model: evaluated on a calmer market than it trained on.** Half the evaluation
   sessions had implied volatility below the training data's 1st percentile.
6. **Generated sessions are longer than training windows** (374 minutes vs 300)
   when used for a full trading day; the last hour is extrapolation.
7. **The final 20–30 minutes of expiry day cannot be priced** from fitted smiles;
   strategies exit at the last priceable minute (typically 14:55–15:09).
8. **Option prices are model prices**, not quotes, for real and generated days
   alike; every fill pays 1% slippage.
9. **NIFTY 2020 model: small evaluation, memorization flagged.** Eleven May
   sessions are all it was scored on, and the copy-rate test flags it (6.7%
   against a 5% limit) on a yardstick built from only 15 held-out sessions.

## Ethical considerations

Market data is public and contains no personal information; the memorization
test is a methodological proxy, not a privacy guarantee for anyone. The main
risk is false confidence: a strategy that survives generated scenarios has
survived *this model's* idea of a bad day, with the defects above. Generated
sessions must never be presented as historical data. Nothing here is investment
advice.

## Monitoring

`drift_run.py` compares each new month of real data with the training data:
share of sessions outside the training range (status: < 10% stable, 10–50%
moderate, > 50% significant — this project's cut-offs), median shift in robust
standard deviations, PSI, and the share of real windows breaking the calibrated
"habit" rules. Retrain or stop using the model when status is significant for
two consecutive months or the habit rate rises above 10%. By that rule the
BankNifty model should have been retrained by October 2025: September and
October 2025 were both significant (81% and 65% of sessions below the training
IV range). Retrospectively, a
monitor built on January 2020 shows February moderate (26% out of range) and
March significant (100%, IV +34 sd, 54% breaking habits).

## Reproduce

```bash
python3 -m unittest discover -s tests
python3 build_v2.py && python3 build_sessions.py
python3 evaluate_v2.py --dataset bnf_2023 --checkpoint out/runs/tcn_gan_seed7.pt --label gan_run2
python3 ml_scores_run.py --dataset bnf_2023 --checkpoint out/runs/tcn_gan_seed7.pt --label gan_run2
python3 stress_run.py --dataset bnf_2023 --checkpoint out/runs/tcn_gan_seed7.pt \
    --drift-calibration out/runs/drift_calibration_gan_run2.json
python3 overfit_run.py --dataset bnf_2023 && python3 drift_run.py
python3 evaluate_v2.py --dataset nifty_2020 --checkpoint out/runs_v2/nifty_2020/tcn_gan_seed7.pt --label gan_2020
python3 ml_scores_run.py --dataset nifty_2020 --checkpoint out/runs_v2/nifty_2020/tcn_gan_seed7.pt --label gan_2020
python3 diagnose_2020.py && python3 drift_by_condition.py
python3 scenario_api.py --port 8800
```

## Results — NIFTY 2020 model

Trained on 61 sessions from January to April 2020, which include the COVID
crash; scored once on 11 sessions in May 2020 (33 windows). Every 5th training
session (15 sessions, 45 windows) was held out of training for the memorization
test. The June holdout was scored once, after the model was final (below).

**Fidelity under protocol v2** (`out/eval_v2_nifty_2020.json`). Same conditions
for every candidate.

| | Real | GAN | Bootstrap | GARCH |
|---|---|---|---|---|
| Excess kurtosis | 3.41 | 3.66 | 15.78 ✗ | 12.48 ✗ |
| acf \|r\| lag 1 | 0.131 | 0.170 | 0.423 ✗ | 0.355 ✗ |
| Leverage (return–volatility correlation) | −0.280 | −0.276 | −0.195 | −0.008 ✗ |
| Sessions with negative leverage | 100% | 100% | 100% | 51.5% ✗ |
| Persistence inside a session (τ, minutes) | 5.46 | 3.18 | 13.70 ✗ | 8.58 |
| Volatility-level spread between sessions | 0.180 | 0.252 | 0.626 ✗ | 0.496 ✗ |
| Bands failed (of 8) | — | **0** | 4 | 5 |

**Hallucination** — 0 of 33 raw paths broke a hard rule, for all three models.
Thirty-three paths cannot show a rate below about 9%, so this says little.

**Regime response** (`out/diagnostics_nifty_2020.json`). The May evaluation
windows hold no calm window, so the protocol's stressed ÷ calm ratio is
undefined there. On the 15 never-seen sessions, which hold all three regimes,
stressed sessions move 6.23× as much as calm ones in real data and 6.15× in
generated data. Unlike the BankNifty model, this one delivers the regime it is
asked for. 2020's regimes are far apart (calm January against the March crash),
which makes the contrast easier to learn.

**Sealed June 2020 holdout** (`out/sealed/opened.json`), opened once on
2026-11-26 by `seal.py` at commit 7419188 with a clean tree, after the drift
retrain had been rejected and this model was final. 18 sessions (52 windows),
built and hashed when protocol v2 was frozen and never loaded before. Nothing in
this project was tuned against it.

| | Real | GAN | Bootstrap | GARCH |
|---|---|---|---|---|
| Excess kurtosis | 3.32 | 3.46 | 19.70 ✗ | 15.72 ✗ |
| acf \|r\| lag 1 | 0.134 | 0.123 | 0.419 ✗ | 0.360 ✗ |
| Clustering gap (floor 0.060) | 0.099 | 0.065 | 0.384 | 0.330 |
| Leverage (return–volatility correlation) | −0.244 | −0.225 | −0.163 | −0.013 ✗ |
| Sessions with negative leverage | 88.5% | 100% | 98.1% | 53.8% ✗ |
| Persistence inside a session (τ, minutes; floor 2.28) | 4.57 | 2.66 | 13.39 ✗ | 8.80 |
| Volatility-level spread between sessions | 0.184 | 0.153 | 0.543 ✗ | 0.474 ✗ |
| Bands failed (of 8) | — | **0** | 4 | 5 |

The generator passes every band on data it never saw, as it did in May; the
baselines fail the same bands as in May. Two passes are narrow: the clustering
gap (0.065 against a floor of 0.060) and within-session persistence (2.66
against 2.28). June holds no calm session, so regime response is not measured
here, and the seal scores fidelity only: the memorization flag and the drift
limitation are unchanged by it.

**Learned scores** (`out/ml_scores_nifty_2020.json`, 5 seeds, split by session):

| | GAN | Bootstrap | GARCH |
|---|---|---|---|
| Discriminative (0 = indistinguishable, 0.5 = always told apart) | 0.23 ± 0.18 | 0.32 ± 0.07 | 0.28 ± 0.13 |
| Predictive (forecast error after training on it ÷ after training on real data) | 1.13 | 1.05 | 1.13 |

The discriminative score has 33 real windows from 11 sessions to work with; a
spread of ±0.18 across seeds means it cannot rank the models.

**Memorization — flagged by the pre-registered rule.** The positive control
was caught (copy rate 100%, membership AUC 1.00), so the test is readable. The
generator's copy rate is **6.7%**, above the 5% limit; its membership AUC is
0.44, below the 0.60 limit. The block bootstrap, which resamples training data
by design, scores 2.0% and 0.44.

What drives the flag (`out/diagnostics_nifty_2020.json`; descriptive, it does
not change the result):

- Compared at equal size (15 sessions each), groups of training sessions sit
  within the copy line of 2.7% of generated windows on average, against 0.75%
  for the never-seen sessions. But the training figure ranges from 0% to 6.7%
  depending on which 15 sessions are drawn, and in 28% of draws the training
  sessions are no closer than the never-seen ones.
- Almost all flagged windows were asked for the "normal" regime (17% of that
  output, against 0.2% of calm and 1.0% of stressed), and they are quiet
  windows (median size 7.0 in the embedding, against 10.9 for the rest).
- Conditioning on never-seen windows produces more flags (7.5%) than
  conditioning on training windows (5.9%). A copier would do the opposite.

So the evidence that the model copies particular training windows is weak, and
the membership attack finds nothing. The rule was fixed before the model
existed, though, and the result stands as flagged. The yardstick is the main
weakness: its copy line is the 1st percentile of 45 held-out windows from 15
sessions, which is in effect their minimum. More held-out sessions, which more
data would give, would make it stable.

**Drift** — see limitations 1 and 2. This model drifts upward, the opposite of
the BankNifty model.

**Not run on this model:** the strategy stress test and the overfitting check.
The 2020 data holds six monthly expiries (front month only), too few expiry
days for either, and the strategy spec is BankNifty's.
