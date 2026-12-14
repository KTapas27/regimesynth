# Vendored QuantLab executor

`/stress` and the "Run a strategy on them" button run a strategy spec through
QuantLab's executor. QuantLab is a separate project; this is a copy of the two
pieces the scenario service needs, so a clone of `regimesynth` can run the
strategy path without a third checkout:

- `qm/` — the spec model, executor and feed (`qm.spec`, `qm.executor`, `qm.runner`)
- `specs/` — the two strategy specs the service names by default

Its only non-standard import is `engine`, which comes from `banknifty-backtest`
and this project already requires.

`RS_QUANTLAB_DIR` still wins when it points at a real QuantLab checkout — this
copy is the fallback, not a replacement. Edit strategies in QuantLab, not here.
