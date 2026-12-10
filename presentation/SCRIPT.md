# RegimeSynth — speaking script

**11 minutes of talk, then 3–5 of questions.** Slides are sparse on purpose: the
detail lives here, not on the screen. Don't read this out word for word — read it
twice tonight and once in the morning, and the shape will stick.

| | slide | min |
|---|---|---|
| 1 | Cover | 0:15 |
| 2 | Problem statement | 0:40 |
| 3 | Forty-two prices → four numbers | 1:00 |
| 4 | The model | 0:50 |
| 5 | **What the course gave this project** | 1:00 |
| 6 | The filter | 1:00 |
| 7 | Freeze the test | 0:45 |
| 8 | **Sealed holdout** | 1:15 |
| 9 | A real strategy | 0:50 |
| 10 | **What measuring caught** | 1:20 |
| 11 | Deployment | 0:40 |
| 12 | Close | 0:20 |
| — | **Live demo** | 2:30 |
|  | **total** | **~11:45** |

If you're running long, cut slide 9 to two sentences and skip the third demo
screen. Don't cut slide 5 or 10 — those are the graded ones.

---

## 1 · Cover — 15 sec

> I'm Tapas. This is RegimeSynth: a generative model for options markets, built
> so that it can be caught lying.
>
> I'll skip the motivation since that was the last presentation, and go straight
> to the problem.

---

## 2 · Problem statement — 40 sec

> A generative model can fail in two ways, and a loss curve shows you neither.
>
> It can **hallucinate** — produce something that looks plausible and is actually
> impossible. And it can **leak** — memorise its training data and hand pieces of
> it back.
>
> The reason these are hard is that in most domains you can't define "impossible."
> A face with six fingers is wrong, but it isn't *illegal*. So people fall back on
> looking at samples and deciding they seem fine.
>
> Options markets are different. Some price shapes aren't unlikely — they're free
> money, so they cannot exist. That turns "is this output impossible?" into
> arithmetic a script can run. **That's the whole reason for the choice of
> domain.**

---

## 3 · Forty-two prices → four numbers — 1 min

> Here's the representation problem, and it's the thing that makes the rest work.
>
> An option chain gives you about forty-two prices every minute. But when the
> index moves, every column quietly starts pointing at a different contract. So
> "column seven" isn't a stable variable, and no sequence model can learn from it.
>
> So each minute gets re-expressed in **log-moneyness** — how far a strike is from
> the current index level — and I fit a curve through it. Strike disappears. Zero
> is always at-the-money.
>
> What comes out is four numbers a minute: the index return, the change in
> at-the-money volatility, the slope of the smile — which is roughly the price of
> fear — and its curvature.
>
> *(pause)*
>
> The payoff is portability. The same code read NIFTY at 8,300 and BankNifty at
> 44,000 without touching the model. **Hold onto that** — carrying it to a second
> market is what exposed a bug I'll show you in three slides.

---

## 4 · The model — 50 sec

> The generator is a conditional temporal-convolutional GAN.
>
> From a user's point of view: you give it a **regime** — calm, normal or stressed
> — a **starting volatility**, and a **days-to-expiry clock**. It gives you back a
> trading session that never happened, minute by minute. Same request, different
> noise, different market.
>
> One architectural choice is worth defending. Volatility has memory that lasts
> longer than a single session. A network that can't see that far simply cannot
> reproduce it. So the dilation stack is sized to give a receptive field of
> **1,021 minutes** against a 300-minute window — the critic sees a whole path at
> once. That was forced by a property of the data, not picked off a shelf.
>
> Trained as WGAN-GP. And it is never shown future path information, evaluation
> data, or the filter's decisions.

---

## 5 · What the course gave this project — 1 min ★

> This is the part I was asked to be explicit about, so let me be concrete. Every
> row here is a place where something from the course **changed a decision** — not
> a place where I used a technique because it was on the syllabus.
>
> **Adversarial training and its instability** is why this is WGAN-GP. The lecture
> point that "the loss going down isn't evidence of anything" is literally why
> there's a separate evaluation protocol at all.
>
> **Mode collapse** is the best example. My critic ended in a mean over time.
> Averaging destroys dispersion — so volatility clustering was *invisible* to the
> critic. It could not have penalised a generator that got it wrong. I replaced it
> with statistics pooling: mean, standard deviation, min and max. **A lecture
> concept found a real bug in my code.**
>
> **Conditional generation** — the course says measure whether the model responds
> to its conditioning. I measured. It under-responds. That's on slide twelve,
> because it's still true.
>
> And **memorization and membership inference** gave me the privacy test, which is
> slide ten.

---

## 6 · The filter — 1 min

> Three numbers.
>
> An **untrained** generator produces impossible paths 84% of the time. The
> **trained** one, before any filtering at all, produces them **zero** percent of
> the time. That's a real result — the filter isn't carrying the generator.
>
> But look at the third number. When I ran my filter over **real** market data
> from March 2020, it rejected **14.2%** of it.
>
> *(pause)*
>
> **My filter called the COVID crash a hallucination.**
>
> What happened is that two of my six "hard" rules had been calibrated on calm
> BankNifty data and then treated as physics. Real March 2020 volatility hit
> 80–105%. My band stopped at 52%.
>
> The lesson generalises well past finance: **calibrate a constraint on the data
> you have, call it a law, and your filter will reject the first genuinely new
> thing it sees.** The hard rules now come from no-arbitrage theorems instead, and
> real 2020 rejection drops to zero.
>
> One caveat before anyone asks: I test butterfly arbitrage within one expiry. I
> do *not* test calendar arbitrage across expiries. So I never claim the output is
> arbitrage-free — only that one named arbitrage is absent.

---

## 7 · Freeze the test — 45 sec

> Eight measures of what a real market does, each with an allowed band. All of
> them written down and **hashed** before the model they would judge existed.
>
> The hash is the mechanism. It's computed from the specification object itself —
> the split rule, the metric definitions, the band edges. So if I had widened a
> band after seeing a result, the hash would move, and every result file claiming
> that protocol would stop matching. Freezing isn't a promise here, it's
> detectable.
>
> Then a **sealed holdout**: June 2020, hashed into the manifest, loaded by
> nothing. The opener verifies the hash, scores the model once, records the commit
> — and refuses to ever run again.
>
> My own caveat: protocol v2's newer metrics were defined after I'd seen the first
> model's numbers during a diagnosis. The sealed set was never touched throughout,
> which is why it still counts.

---

## 8 · Sealed holdout — 1:15 ★

> This is the result.

*(Say nothing for two seconds. Let them read the zero.)*

> Zero of eight bands failed. The block bootstrap failed four. GJR-GARCH failed
> five.
>
> Three things make that count. The bands were **frozen before the model
> existed**. The file was **hash-verified and opened exactly once**. And both
> baselines got **identical conditioning** and the same single shot — they're not
> strawmen, they're the standard tools, and on fat tails and clustering they're
> badly off while the generator is inside the band.
>
> The discriminating one is persistence — how long volatility stays elevated
> inside a session. Real is 4.6 minutes. The bootstrap gives 13, because
> resampling blocks destroys the long structure. The generator gives 2.7, inside
> the band.
>
> And the limit, in my own words: **this is one dataset and one opening.** It is
> not a claim that this method always wins.

---

## 9 · A real strategy — 50 sec

> What is any of this *for*.
>
> A short strangle, run by an unmodified backtesting engine, over 33 real expiry
> days and 660 generated ones. Identical pricing on both sides, so the only
> difference is the market.
>
> Be clear about the limitation: **no source reproduces history's P&L
> distribution**, the generator included — all three are rejected at the 1% level.
> So this is not for forecasting returns.
>
> What it *is* for is the middle number. I took the strategy variant that
> performed best across history, and ran it on generated markets. It ranks
> **eighteenth of twenty-five** — with a negative Sharpe. The probability of
> backtest overfitting across that grid is 0.50.
>
> Thirty-three days is not enough evidence to pick a winner. That's the honest
> use: stress-testing a choice you were about to make on very little data.

---

## 10 · What measuring caught — 1:10 ★

> This is the part I'd most want you to take away.
>
> Building the evaluator first caught six faults, and four of them were mine.
>
> Overnight gaps were being treated as one minute of trading, which inflated
> exactly the statistic I was proudest of — kurtosis fell from 123 to 10.5 when I
> fixed it. My reference was computed in-sample, so every method looked good,
> including the broken ones. The critic's mean pooling, which I just described.
> And one headline metric turned out to be measuring **my file layout** rather
> than the market — I had already written that number down, and I had to retract
> it.
>
> The fifth is the privacy test. On NIFTY 2020, the copy rate came out at 6.7%
> against a 5% limit I'd set in advance. **So memorization is flagged.** On
> BankNifty the numbers look clean — but my own positive control failed to catch a
> deliberate copier, so the test wasn't sensitive enough to read, and I report it
> as inconclusive. I'm not allowed to use numbers that look good when the control
> says the instrument was broken.
>
> *(pause)*
>
> And the sixth wasn't mine at all. Auditing the option cache before modelling
> it — 34.7 million chain entries — turned up 0.09% sitting at implausible
> strikes, worst case about four times away from the index. It's upstream, not
> my fetcher: the same wrong strike appears in the call chain *and* the put
> chain at the same minute, and those are two separate API calls.
>
> *(pause)*
>
> Three of these would have made the project look **better** if I'd left them in.
> The habit that caught all six was the same: measure before you build the fix.

---

## 11 · Deployment — 40 sec

> Clone it, `make setup`, `make serve` — you get a browser UI and a JSON API.
>
> It ships with the weights, which are 1.6 MB. That's the key split: **inference
> needs weights, training needs data.** The option chains behind training are tens
> of gigabytes from a personal broker account and aren't redistributable — so they
> don't ship, and I say so rather than blurring it.
>
> `make verify` runs 43 checks. It recomputes the frozen protocol's hash from the
> code and matches it against every result file claiming it, re-hashes every data
> file, and re-derives that no trading day appears in two splits. A fresh 14 MB
> clone reproduces the sealed verdict **bit-exact**, and CI runs all of it on a
> clean machine.
>
> One thing I'd point at: the weights are published so the service runs. They are
> **not** a privacy claim — memorization on 2020 was flagged.

---

## 12 · Close — 20 sec

> If there's one sentence: **build the judge before the thing being judged, and
> freeze it before you look.**
>
> It earned one clean number on a sealed holdout, and it caught five faults I
> would otherwise have shipped. It still under-responds to its conditioning, it
> still drifts, and the fix that solved the drift was rejected by a rule I'd
> written first — because it cost volatility clustering.
>
> Let me show you.

---

# Live demo — 2:30

Open `regimesynth_demo.html`. Four tabs across the top.

### Screen 1 — "Which one is the real market?" (60 sec)

> Both of these are one trading session from the sealed June 2020 holdout. One is
> real. The other was generated, conditioned on the same regime, the same clock
> and the same opening volatility.
>
> Show of hands — who thinks A?

*(Take the vote. Click **Next pair** twice more, vote each time. Then reveal.)*

> The score's about even, which is roughly what you'd expect from guessing.
>
> And here's the thing: **this is the evaluation method my whole project argues
> against.** Looking at pictures feels like evidence and isn't. That's why the
> next tab exists.

### Screen 2 — The sealed result (40 sec)

> Same numbers as the slide, but these are read live from the committed result
> file. Zero, four, five.

### Screen 3 — The filter (30 sec)

> The 84 / 0.0 / 14.2 story, with the full write-up of what went wrong underneath.

### Screen 4 — A strategy on it (20 sec)

> And the strangle, with the 18-of-25 result.

### If the room has internet and you're feeling confident (optional, 40 sec)

In a terminal:

```bash
cd ~/regimesynth && make serve
```

> This is the live service. I'll ask for a stressed market at 30% volatility.

*(Click **Generate sessions**.)*

> Notice what it says at the top — it's warning me that these sessions trend
> upward when real ones don't. That's a known defect in my generator, and the
> **service reports it on every response.** A risk tool that hides its own failure
> mode is worse than no risk tool.

---

# Likely questions

**"Isn't 52 windows too small to conclude anything?"**
> Yes, and I don't conclude much from it. It's one opening on one dataset. What it
> does establish is that nothing was tuned against it — which is a different
> claim, and the only one I make.

**"Couldn't the generator just be memorising?"**
> On 2020 it's flagged — copy rate 6.7% against my 5% limit. I'm not claiming it
> isn't memorising. On BankNifty my control failed, so that test is unreadable and
> I report it as inconclusive rather than clean.

**"Why a GAN and not a diffusion model?"**
> The protocol was written to treat both identically — same split, conditioning,
> metrics, sample count and seed policy — so the comparison is a fair one when I
> run it. The GAN came first because the receptive-field requirement was the
> binding constraint and a TCN made that explicit.

**"How do I know you didn't move a threshold?"**
> The protocol hash is computed from the specification object. If a band moved,
> the hash moves, and all 41 result files claiming that protocol stop matching.
> `make verify` recomputes it from the code in front of you.

**"Is the output arbitrage-free?"**
> No, and I never claim that. I test butterfly arbitrage within one expiry. I
> don't test calendar arbitrage across expiries.

**"Can this make money?"**
> That's not what it's for, and the P&L distributions are rejected against history
> at the 1% level. It's for finding out whether a strategy you picked on 33 days
> of data was luck.

**"What's the single biggest weakness?"**
> It under-responds to its conditioning. Ask it for a calmer or busier market and
> it moves too little — real goes up 23% from calm to normal, generated goes up 8%.
> It gets the *shape* of volatility right and varies the *level* too little.
