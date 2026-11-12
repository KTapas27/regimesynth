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
| Versions | **BankNifty model**: GAN run 2, trained 2026-10-08 at commit `6db0520`, 1,100 generator updates. **NIFTY 2020 model**: see the last section |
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
| NIFTY evaluation | 2020-05-09 → 2020-05-28 | 11 sessions, 33 windows | scored |
| NIFTY sealed holdout | 2020-05-29 → 2020-06-25 | 18 sessions, 52 windows | **never scored**; hashed; opened once by `seal.py` |

## Results — BankNifty model

**Fidelity under protocol v2** (`out/eval_v2_bnf_2023.json`). Same conditions
for every candidate.

| | Real | GAN | Bootstrap | GARCH |
|---|---|---|---|---|
| Excess kurtosis | 4.40 | 6.06 | 20.75 ✗ | 18.72 ✗ |
| acf \|r\| lag 1 | 0.193 | 0.282 | 0.245 | 0.199 |
| Leverage (return–volatility correlation) | −0.279 | −0.293 | −0.277 | +0.001 ✗ |
| Persistence inside a session (τ, minutes) | 3.65 | 4.10 | 7.58 ✗ | 7.10 |
| Volatility-level spread between sessions | 0.224 | 0.110 ✗ | 0.212 | 0.241 |
| Bands failed (of 8) | — | **1** | 2 | 3 |

**Hallucination** — share of raw output breaking a hard rule (butterfly
arbitrage, Lee's bound, volatility outside 2–200%, broken wings): untrained
generator 84%; trained **0 of 390**; bootstrap 0.5%; GARCH 0.8%.

**Learned scores** (`out/ml_scores_bnf_2023.json`, 5 seeds, split by session):

| | GAN | Bootstrap | GARCH |
|---|---|---|---|
| Discriminative (0 = indistinguishable, 0.5 = always told apart) | 0.37 ± 0.05 | 0.14 ± 0.06 | 0.36 ± 0.08 |
| Predictive (forecast error after training on it ÷ after training on real data) | 1.18 | 1.02 | 1.25 |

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
| GARCH | −₹7,193 | 14% | ₹24,180 | ₹33,266 | no (p < 0.001) |

**Backtest overfitting** (`out/overfit_bnf_2023.json`) — over 25 variants of
premium target and stop-loss: history's best (premium 200, stop 60%) survives
deflation (DSR 0.93) but the probability of backtest overfitting is 0.50, so the
choice between variants is not supported by 33 days; on generated days the same
variant ranks 18th of 25.

## Limitations and known defects

1. **Return drift tied to time to expiry.** Uncorrected, the generator falls
   about 2.6% per 300 minutes near expiry, where real markets average zero.
   The critic judges minute increments, where 0.002% a minute is invisible.
   Every protocol band subtracts the mean, so the protocol did not see it
   either. A post-hoc correction (`rs/calibration.py`), fitted on training data
   only, removes the average drift (on evaluation windows: −0.637% → −0.008%,
   real −0.006%). It is applied by default and labelled in every output.
2. **Generated sessions trend about 1.9× as much as real ones** even after that
   correction (window-return spread 0.81% against 0.41%). Expect a short-volatility
   strategy to look worse on generated days than it would in a real market.
3. **Weak response to the regime it is asked for.** Calm → normal raises real
   volatility 23% and generated volatility 8%. The between-session level spread
   fails its band (ratio 0.49 against 0.50).
4. **Easily distinguished.** A small classifier tells generated sessions from
   real ones about 87% of the time.
5. **Evaluated on a calmer market than it trained on.** Half the evaluation
   sessions had implied volatility below the training data's 1st percentile.
6. **Generated sessions are longer than training windows** (374 minutes vs 300)
   when used for a full trading day; the last hour is extrapolation.
7. **The final 20–30 minutes of expiry day cannot be priced** from fitted smiles;
   strategies exit at the last priceable minute (typically 14:55–15:09).
8. **Option prices are model prices**, not quotes, for real and generated days
   alike; every fill pays 1% slippage.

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
python3 scenario_api.py --port 8800
```

## NIFTY 2020 model

Training in progress at the time of writing (1,100 generator updates on 61
sessions, January–April 2020). Results, memorization on same-period held-out
sessions, and — only when its owner decides the model is final — the sealed
June holdout will be added here.
