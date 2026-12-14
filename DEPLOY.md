# Deploying and reproducing RegimeSynth

Two claims are made here, and each one has a command behind it.

**Usable** — someone who is not me can run the thing and get an answer out of it.
**Reproducible** — someone who is not me can check that the published numbers are
the numbers this code produces, rather than taking my word for it.

---

## 1. Run it

> **Access.** `regimesynth` and `banknifty-backtest` are both needed; whether an
> anonymous `git clone` works depends on whether they are public at the time you
> read this. If they are private you need to be a collaborator, and the Docker
> build needs either `--build-arg GH_TOKEN=...` or the local-context form shown
> in the Dockerfile. `quantlab` is separate and no longer needed: `vendor/quantlab`
> carries the executor and the two default specs that `/stress` uses.

### The fastest path: Docker

```bash
git clone https://github.com/KTapas27/regimesynth.git && cd regimesynth
docker build -t regimesynth .
docker run --rm -p 8800:8800 regimesynth
```

Open <http://127.0.0.1:8800/>. The build **fails** if `verify.py` fails, so an image
that starts is an image whose results reproduce.

The image carries the generator weights (1.6 MB each) and clones the backtest engine
it imports. It needs no market data, because inference needs weights and training
needs data — see §4.

### From a checkout

```bash
git clone https://github.com/KTapas27/banknifty-backtest.git ~/banknifty-backtest
git clone https://github.com/KTapas27/regimesynth.git ~/regimesynth
cd ~/regimesynth && make setup
```

```bash
make doctor
```

`doctor` prints what is present and what is missing before anything else runs.
Then:

```bash
make serve
```

Locations are overridable; nothing is hard-coded to a home directory:

| Variable | Default | Needed for |
|---|---|---|
| `RS_ENGINE_DIR` | `~/banknifty-backtest` | everything — pricing, calendar, market snapshots |
| `RS_QUANTLAB_DIR` | `~/quantlab`, else `vendor/quantlab` | `/stress` only (strategy specs and the executor). Falls back to the vendored copy when no checkout is there, so a plain clone can run `/stress`. |

### What the service does

| Route | What you get |
|---|---|
| `/` | the browser UI |
| `/health` | which models and regimes are loaded |
| `/scenarios` | N generated sessions, their index risk (VaR, expected shortfall, drawdown), and example paths |
| `/stress` | a QuantLab strategy spec run on those sessions through the unmodified executor: its P&L distribution |

```bash
curl "http://127.0.0.1:8800/scenarios?dataset=nifty_2020&regime=stressed&n=100&iv0=0.35&spot=9500&dte=0"
```

Every response carries a `drift_check`. The generator has a known time-to-expiry
drift; the calibration removes it *on average over training conditions*, not for
any particular request, so the service says when a given request's output is
trending and tells you not to read its tail figures as a forecast. This is in the
product, not just in the documentation, because a risk tool that hides its own
failure mode is worse than no risk tool.

---

## 2. Verify it

```bash
make verify
```

Runs in seconds, needs no data beyond the repo, and checks six things. It prints
`SKIP`, never a silent pass, when a file it wanted is absent.

| Check | What it re-derives |
|---|---|
| `env` | installed versions against the pinned ones |
| `protocol` | the SHA-256 of the frozen evaluation spec, **recomputed from the code**, against all 57 artifacts that claim to have run under it (16 under v1, 41 under v2) |
| `files` | every SHA-256 in `out/manifest_v2.json` against the file on disk |
| `seal` | the sealed holdout's hash, that it was opened once, that the tree was clean, that the recorded commit exists |
| `splits` | that no trading day appears in two splits, that each split is chronologically after the last, that the buffer is discarded — the leakage check, re-derived rather than trusted |
| `bands` | the pass/fail arithmetic behind the headline table, recomputed from the band edges and cross-checked against both the summary CSV and `opened.json` |

```bash
make deep
```

Additionally reloads the committed checkpoint, regenerates the sealed sessions at
the recorded seed, recomputes all 13 metrics, and compares them to what was written
when the seal was opened on 2026-11-26.

Current result on a clean checkout: **43 passed, 0 failed, 0 skipped**, with the
regenerated metrics **bit-exact** against `out/sealed/opened.json` and the band
verdict unchanged at 0 of 8 failed. `make test` runs 239 unit tests alongside it.

The protocol hash is the load-bearing one. It is computed from the specification
object in `rs/protocol.py` — split rule, metric definitions, band edges, acceptance
rule — so if any threshold had been widened after seeing a result, the hash would
move and all 41 v2 artifacts would stop matching. That is the mechanism; the
`verify` output is the evidence.

---

## 3. What is in the repository

| | |
|---|---|
| `rs/` | the library: features, protocol, axioms, metrics, baselines, training, scenarios |
| `scenario_api.py`, `web/` | the service and its UI |
| `verify.py` | the reproducibility check above |
| `out/manifest_v2.json` | the frozen split: hashes, window counts, every session date by split |
| `out/sealed/opened.json` | the one result nothing was tuned against |
| `out/dashboard/*.csv` | every published table |
| `out/runs*/`, `out/runs_v2/` | per-run provenance: commit, protocol hash, seed, config |
| `out/windows_*_v2_nifty_2020.npz` | the complete protocol-v2 window set, 1.4 MB |
| `MODEL_CARD.md` | what the model does badly, stated before anyone asks |
| `tests/` | 239 tests over the protocol, axioms, metrics, splits and memorization (`make test`) |

---

## 4. What cannot be reproduced from this repository, and why

**Training from raw option data.** Building windows from scratch needs the cached
BankNifty and NIFTY option chains — tens of gigabytes, from the author's own broker
account. They are not redistributable and are not here. What *is* here is every
derived artifact downstream of them, each one hash-linked to the manifest.

So the boundary is: **the published results are verifiable; the raw data is not
shipped.** `verify.py --deep` closes most of that gap by regenerating from the
committed checkpoint rather than asking you to trust the recorded numbers.

**The weights are not a privacy guarantee.** The membership-inference control on the
2020 model was flagged (`MODEL_CARD.md`). The checkpoints are published so the
service runs, not because the training data is safe from them. They should not be
treated as a template for releasing a model trained on anyone else's data.

**`/stress` uses QuantLab's executor, which ships here.** The strategy executor
and specs belong to a separate project; `vendor/quantlab` carries the two pieces
the service names by default, so a plain clone runs the strategy path. Point
`RS_QUANTLAB_DIR` at a real checkout to use that instead — it wins when present.

---

## 5. Hosted

| | |
|---|---|
| Risk Desk dashboard | <https://claude.ai/artifact/NN9gh5WjTRk9uS9uaeQ16N> |
| Demo | <https://claude.ai/artifact/3FLujKfECXUm6J1f1PFBXh> |
| Slides | <https://claude.ai/artifact/SBfm98VtFPnhnQ3wKwGeDY> |

These are read-only views of committed artifacts; the live generative service is
the one you run above.
