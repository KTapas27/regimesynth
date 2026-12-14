# Deployment email — draft to copy and paste

**Subject:** RegimeSynth — deployed project, contributions, and how to verify it

---

Dear Sir/Madam,

Following today's presentation, here is the deployed project and a summary for
grading.

**Repository:** https://github.com/KTapas27/regimesynth
**Backtesting engine (separate repo, cloned automatically by `make setup`):**
https://github.com/KTapas27/banknifty-backtest

Both repositories are public.

**Run it in three commands.** No dataset download, no GPU, no credentials:

    git clone https://github.com/KTapas27/regimesynth && cd regimesynth
    make setup
    make serve      # browser UI and JSON API at http://127.0.0.1:8800/

In the browser, **Generate sessions** asks the model for markets and prices
them; **Run a strategy on them** puts a short strangle through an unmodified
backtesting engine across those generated markets. Both run from this clone
alone — the strategy executor is vendored in `vendor/quantlab`.

Ask it for a market — a regime, a starting volatility, a days-to-expiry clock —
and it generates trading sessions that never happened, prices them, and returns
their risk. A trained model ships with the repository (1.6 MB of weights), which
is why a clone runs without the training data.

**Check that the published numbers are real:**

    make verify     # file hashes, split disjointness, the protocol hash
    make deep       # the above, plus re-scoring the sealed holdout
    make test       # 239 unit tests

`make deep` reloads the shipped weights, regenerates the sealed-holdout
sessions at the recorded seed, and compares all 13 metrics against the
committed record. On a clean clone of this repository it reports **41 passed,
0 failed, 2 skipped** and the band verdict is unchanged — the sealed result is
reproduced bit-exact. The 2 skips are the BankNifty tensors, which are not
shipped; they are reported as SKIP rather than passed silently. GitHub Actions
runs the same checks on a clean machine.

I verified this the way you would: an anonymous clone into an empty directory,
13 MB, then `verify.py --deep` with nothing else installed.

---

## What the project is

A conditional generative model (TCN-GAN, trained WGAN-GP) for intraday index
options, built so that its two characteristic failures can be measured rather
than judged by eye: **hallucination** — producing output that cannot exist — and
**memorization** — handing back pieces of its training data.

## What is novel

1. **Hallucination is measured against a known support, not taste.** In most
   domains you cannot define "impossible". In options, no-arbitrage theory does:
   butterfly convexity, Lee's moment bounds, positivity. So "is this sample
   outside the support of real markets?" is arithmetic a script runs. An
   untrained generator produces impossible paths 84% of the time; the trained
   one produces none out of 390 — while the two standard baselines still produce
   them (0.5% and 1.0%).

2. **The evaluation protocol is frozen by a hash computed from itself.** Eight
   stylized-fact bands were written down and SHA-256'd before the model they
   judge existed. Widen a band afterwards and the hash moves, so every result
   file claiming that protocol stops matching. `make verify` recomputes it from
   the source. The freeze is detectable, not merely promised.

3. **A sealed holdout, opened exactly once.** June 2020 — 18 sessions, 52
   windows — hashed into the manifest, loaded by nothing, scored once on
   2026-11-26 with the commit recorded. The result: **0 of 8 bands failed for the
   generator, 4 for a block bootstrap, 5 for GJR-GARCH**, all three under
   identical conditioning and a single shot.

4. **A privacy test with a positive control that must fire.** The memorization
   test includes a deliberate copier it is required to catch. On NIFTY 2020 the
   copy rate came out at 6.7% against a 5% limit set in advance, so
   **memorization is flagged**. On BankNifty the control failed to catch the
   copier, so that result is reported inconclusive rather than clean.

5. **The service reports its own defect on every response.** Generated sessions
   carry a time-to-expiry drift. Rather than documenting that only in a model
   card, every API response includes a `drift_check` field stating the measured
   drift for that request.

## Scope of the work

- Two markets, 387 cached option-chain files, 819,638 chain snapshots,
  34.7 million chain entries, audited before modelling.
- That audit found 31,292 entries (0.090%) at strikes that cannot exist — the
  worst more than six times the index level — present identically in the call
  and put chains, which are two separate API calls, so the fault is upstream.
- Two protocol versions, both hashed; six acceptance metrics retained, one
  withdrawn after it was found to measure file layout rather than the market.
- 239 unit tests, 43 reproducibility checks, continuous integration.
- A service that runs from a 13 MB clone with no dataset, GPU or credentials.
- Building the evaluator before the model caught **six faults, four of them my
  own**. Three of the six would have made the results look better had they gone
  unfixed.

## What the project does not claim

Stated plainly, because the protocol was designed to make these distinguishable:
the output is **not** arbitrage-free (one named arbitrage is tested, within a
single expiry); the model is **not** private (memorization is flagged on 2020);
generated sessions are **not** independent statistical evidence; and the sealed
result is one dataset and one opening, not a claim that the method always wins.

## Individual contributions

<!-- Replace this block. If the project is solo, say so in one line and delete
     the table. If there are team members, name each and give one concrete
     sentence per person — graders read this part closely. -->

| Member | Contribution |
| --- | --- |
| Tapas Kammula | [data pipeline, model, evaluation protocol, deployment — edit] |
| [Name] | [contribution] |

Regards,
Tapas Kammula
