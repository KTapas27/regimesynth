# RegimeSynth — speaking script

**One-on-one with the professor.** Ten minutes of talk and under two of demo,
inside the 12-minute cap — the margin is deliberate, because one listener
interrupts and you want room to answer without losing the thread. Slides are
sparse on purpose: the detail lives here, not on the screen. Don't read this out
word for word — read it twice tonight and once in the morning, and the shape will
stick.

Budgets below are measured, not guessed: they're the word count of what's written
here at a normal technical-talk pace of about 155 words a minute. Speak slower
than that and the total runs to 13 minutes, so if you know you slow down under
pressure, take the cuts in the note below before you start.

| | slide | words | min |
|---|---|---|---|
| 1 | Cover | 31 | 0:12 |
| 2 | Problem statement | 101 | 0:40 |
| 3 | The system in one picture | 99 | 0:40 |
| 4 | Forty-two prices → four numbers | 129 | 0:50 |
| 5 | The model | 115 | 0:45 |
| 6 | **What the course gave this project** | 163 | 1:05 |
| 7 | The filter | 136 | 0:55 |
| 8 | Freeze the test | 116 | 0:45 |
| 9 | **Sealed holdout** | 104 | 0:50 |
| 10 | A real strategy | 115 | 0:45 |
| 11 | **What measuring caught** | 240 | 1:35 |
| 12 | Close | 88 | 0:35 |
| | *slide transitions* | — | 0:35 |
| — | **Live demo** (live service) | 208 | 1:40 |
| | **total** | **1,645** | **~11:50** |

**If you're running long**, in this order: skip demo screen 3 (−25s),
cut slide 10 to its first and last sentence (−25s), and drop the second half of
slide 4 — the four channels are on the slide anyway (−20s). Don't cut slide 6 or
11; those are the graded ones.

**One-on-one changes two things.** Let them talk: if they interrupt on slide 6,
answer it there rather than saying "that's coming up." Slide 3 exists so that
you can point at the box instead. And the demo is a
conversation, not a performance — you ask them to pick, you don't take a vote.

---

## 1 · Cover — 12 sec

> I'm Tapas. RegimeSynth is a generative model for options markets, built so that
> it can be caught lying.
>
> Skipping the motivation — that was last time — straight to the problem.

---

## 2 · Problem statement — 35 sec

> A generative model can fail two ways, and a loss curve shows you neither. It can
> **hallucinate** — produce something plausible that is actually impossible. And
> it can **leak** — memorise training data and hand pieces back.
>
> These are hard because most domains can't define "impossible." A face with six
> fingers is wrong, but it isn't *illegal* — so people eyeball samples and decide
> they look fine.
>
> Options markets are different. Some price shapes aren't unlikely — they're free
> money, so they cannot exist. That makes "is this impossible?" arithmetic a
> script can run. **That's the whole reason for the domain.**

---

## 3 · The system in one picture — 40 sec

> Before any detail, here is the whole thing on one slide.
>
> Market data comes in on the left and becomes four numbers a minute. The
> generator turns a request — a regime, a starting volatility, an expiry clock —
> into a session that never happened. The filter checks that it is possible. A
> session comes out on the right.
>
> Two things hang off that line. The **critic** underneath exists only while the
> model is training. And the **protocol** on the right was written and hashed
> before any of this existed.
>
> Everything after this slide is one of these boxes.

---

## 4 · Forty-two prices → four numbers — 50 sec

> The representation problem first — it's what makes the rest work.
>
> Forty-two prices a minute. But when the index moves, every column quietly
> points at a different contract — so "column seven" isn't a stable variable, and
> no sequence model can learn from it.
>
> So each minute is re-expressed in **log-moneyness** — how far a strike sits from
> the index — and I fit a curve through it. Strike disappears; zero is always
> at-the-money. Out come four numbers a minute: the index return, the change in
> at-the-money volatility, the slope of the smile — roughly the price of fear —
> and its curvature.
>
> The payoff is portability: the same code read NIFTY at 8,300 and BankNifty at
> 44,000 untouched. **Hold onto that** — the second market exposed a bug.

---

## 5 · The model — 45 sec

> The generator is a conditional temporal-convolutional GAN.
>
> From the outside: give it a **regime** — calm, normal or stressed — a
> **starting volatility** and a **days-to-expiry clock**, and it returns a trading
> session that never happened, minute by minute. Same request, different noise,
> different market.
>
> One architectural choice is worth defending. Volatility's memory outlasts a
> single session, and a network that can't see that far cannot reproduce it. So
> the dilation stack gives a receptive field of **1,021 minutes** against a
> 300-minute window — the critic sees a whole path at once. Forced by the data,
> not picked off a shelf.
>
> Trained as WGAN-GP, and never shown future paths, evaluation data, or the
> filter's decisions.

---

## 6 · What the course gave this project — 1 min ★

> This is the part I was asked to be explicit about. Every row is a place where
> the course **changed a decision** — not where I used a technique because it was
> on the syllabus.
>
> **Adversarial training and its instability** is why this is WGAN-GP. And "the
> loss going down isn't evidence of anything" is why there's a separate evaluation
> protocol at all.
>
> **Mode collapse** is the best example. My critic ended in a mean over time —
> averaging destroys dispersion, so volatility clustering was *invisible* to it.
> It could not have penalised a generator that got it wrong. I replaced it with
> statistics pooling: mean, standard deviation, min and max. **A lecture concept
> found a real bug in my code.**
>
> **Conditional generation** — the course says measure whether the model responds
> to its conditioning. I measured, and the answer differs by model. The BankNifty
> model under-responds: ask it for a busier market and real volatility rises 23%
> while generated rises 8%. The NIFTY 2020 model's response matches real data.
>
> And **memorization and membership inference** gave me the privacy test — I'll
> get to it, and the answer isn't clean.

---

## 7 · The filter — 55 sec

> Three numbers.
>
> An **untrained** generator produces impossible paths 84% of the time.
> **Trained**, before any filtering, zero percent — the filter isn't carrying the
> generator.
>
> Then the third. Run that same filter over **real** March 2020 data and it
> rejects **14.2%** of it.
>
> *(pause)*
>
> **My filter called the COVID crash a hallucination.**
>
> Two of my six "hard" rules were calibrated on calm BankNifty data, then treated
> as physics. March 2020 volatility hit 80–105%. My band stopped at 52%.
>
> That generalises past finance: **calibrate a constraint on the data you have,
> call it a law, and it rejects the first genuinely new thing it sees.** The hard
> rules now come from no-arbitrage theorems, and real 2020 rejection drops to
> zero.
>
> Caveat: butterfly arbitrage within one expiry, not calendar across. One named
> arbitrage is absent; the output isn't arbitrage-free.

---

## 8 · Freeze the test — 45 sec

> Eight measures of what a real market does, each with an allowed band — written
> down and **hashed** before the model they judge existed.
>
> The hash is computed from the specification itself: split rule, metric
> definitions, band edges. Widen a band after seeing a result and the hash moves —
> every file claiming that protocol stops matching. Freezing isn't a promise here,
> it's detectable.
>
> Then a **sealed holdout**: June 2020, hashed into the manifest, loaded by
> nothing. The opener verifies the hash, scores once, records the commit, and
> refuses to run again.
>
> Caveat: v2's newer metrics came after I'd seen the first model's numbers. The
> sealed set was never touched, which is why it still counts.

---

## 9 · Sealed holdout — 50 sec ★

> This is the result.

*(Say nothing for two seconds. Let them read the zero.)*

> Zero of eight bands failed. Block bootstrap failed four. GJR-GARCH failed five.
>
> Three things make that count. The bands were **frozen before the model
> existed**. The file was **hash-verified and opened exactly once**. And both
> baselines got **identical conditioning** and the same single shot — standard
> tools, not strawmen.
>
> The discriminating measure is persistence — how long volatility stays elevated
> inside a session. Real is 4.6 minutes. The bootstrap gives 13, because
> resampling blocks destroys long structure. The generator gives 2.7, inside the
> band.
>
> The limit, in my words: **one dataset, one opening.** Not a claim that this
> always wins.

---

## 10 · A real strategy — 45 sec

> What is this *for*.
>
> A short strangle, run by an unmodified backtest engine, over 33 real expiry days
> and 660 generated ones — identical pricing both sides, so the only difference is
> the market.
>
> Limitation first: **no source reproduces history's P&L distribution**, the
> generator included; all three are rejected at the 1% level. Not for forecasting
> returns.
>
> The middle number is the point. I took the variant that performed best across
> history and ran it on generated markets: **eighteenth of twenty-five**, negative
> Sharpe. Probability of backtest overfitting across that grid is 0.50.
>
> Thirty-three days can't pick a winner. That's the honest use — stress-testing a
> choice you were about to make on very little data.

---

## 11 · What measuring caught — 1:35 ★

> The part I'd most want you to take away. Building the evaluator first caught six
> faults, and four were mine.
>
> Overnight gaps were counted as one minute of trading, inflating exactly the
> statistic I was proudest of — kurtosis fell from 123 to 10.5 when I fixed it. My
> reference was computed in-sample, so every method looked good, broken ones
> included. The critic's mean pooling, from the course slide. And one headline
> metric turned out to measure **my file layout**, not the market — I'd already
> written that number down, and I retracted it.
>
> Fifth is the privacy test. On NIFTY 2020 the copy rate came out at 6.7% against
> a 5% limit set in advance — **so memorization is flagged.** On BankNifty the
> numbers look clean, but my positive control failed to catch a deliberate copier,
> so I report it as inconclusive rather than clean. I don't get to use numbers
> that look good when the control says the instrument was broken.
>
> *(pause)*
>
> The sixth wasn't mine. Auditing the option cache first — 34.7 million chain
> entries — turned up 0.09% at implausible strikes. The worst one is a strike
> **more than six times the index level**. It's upstream, not my fetcher: the
> same wrong strike appears in the call chain *and* the put chain at the same
> minute, from two separate API calls.
>
> Three of these would have made the project look **better** left in. The habit
> that caught all six: measure before you build the fix.

---

## 12 · Close — 35 sec

> One sentence if there's only one: **build the judge before the thing being
> judged, and freeze it before you look.**
>
> It earned one clean number on a sealed holdout and caught six faults I'd
> otherwise have shipped. And it deploys: `make verify` runs 28 checks, `make
> deep` runs 43, and a fresh 14 MB clone reproduces that sealed verdict
> bit-exact.
>
> The BankNifty model still under-responds to its conditioning, both models still
> drift, and the fix for the drift was rejected by a rule I'd written first — it
> cost volatility clustering.
>
> Let me show you.

---

# Live demo — 1:40

**Start the service before the talk, not during it.** In a terminal, well before
you present:

```bash
cd ~/regimesynth && make serve
```

Open `http://127.0.0.1:8800/` and click **Generate sessions** once to warm it —
the first request loads torch and is slower than the rest. Leave that tab open
beside `regimesynth_demo.html`.

One-on-one, hand them the laptop if they reach for it.

### Screen 1 — "Which one is the real market?" (35 sec)

*In `regimesynth_demo.html`, tab 1.*

> Both of these are one trading session from the sealed June 2020 holdout. One is
> real. The other was generated on the same regime, the same clock and the same
> opening volatility.
>
> Which one would you say is real?

*(Let them answer, then reveal. One more pair, then stop.)*

> And here's the thing: **this is the evaluation method my whole project argues
> against.** Looking at pictures feels like evidence and isn't. So let me show
> you the thing itself instead.

### Screen 2 — Ask the model for a market (40 sec)

*Switch to the service tab. Regime **stressed**, starting vol **0.30**, 100
sessions. Click **Generate sessions**.*

> That just ran the generator. A hundred sessions that have never existed,
> conditioned on a stressed regime, priced, and turned into a risk number &mdash;
> about a second and a half.
>
> Now read the line at the top. It is telling me that these sessions trend upward
> by 1.9% when real ones average about zero. **That is a defect in my generator,
> and the service reports it on every single response.** A risk tool that hides
> its own failure mode is worse than no risk tool.

### Screen 3 — Run a real strategy on it (25 sec)

*Click **Run a strategy on them**.*

> And that is an unmodified backtesting engine &mdash; the same one I use on real
> expiry days &mdash; pricing a short strangle across a hundred markets that
> never happened. Mean, VaR, expected shortfall, worst case.
>
> That is the product. Not a picture of a market: a market you can run something
> against.

### If they ask about the drift (optional, 20 sec)

*Set **Drift calibration** to `off (raw generator)` and regenerate.*

> This is the raw generator: the drift goes from 1.9% to **4.2%**. The
> calibration removes it on average, not per request &mdash; which is why the
> warning stays on even when it is switched on.

### If the service will not start

Tabs 2, 3 and 4 of `regimesynth_demo.html` hold the sealed result, the filter and
the strategy as static pages. They repeat the slides, so use them only as a
fallback &mdash; say "the live version is in the repository" and move on.

---

# Where the generative weight sits

This is a Generative AI course, so the examiner is grading the generative
modelling, not the finance. Strikes and strangles are apparatus. Spend twenty
seconds on log-moneyness and move on.

**The reframe, worth saying out loud early:** the hardest open problem in
generative modelling is not architecture, it is knowing whether the thing is any
good. Likelihood-free models cannot be scored by likelihood, single-score metrics
are gameable, and looking at samples is worthless. Options are the one domain
where the **support of the real distribution is known analytically** — so "is
this sample outside the support?" is arithmetic, not taste. The protocol is
generative-AI work, not scaffolding around it.

**Three beats to lean on.**

1. *The critic was blind to a mode of variation* (slide 6). Not a bug — a failure
   of the adversarial game. Mean pooling over time collapses dispersion, so
   volatility clustering was invisible to the critic and there was no gradient
   pressure on that axis at all. The generator was optimal with respect to a
   critic that could not see.
2. *The architecture was forced by the target distribution* (slide 5). Eight
   dilated blocks, 1,021 minutes of receptive field against a 300-minute window,
   because volatility memory outlasts a session.
3. *Conditional generation, measured rather than asserted* (slide 6). Measured per
   model: BankNifty under-responds, NIFTY 2020 matches real data.

**Two more, a sentence each.** The privacy test's sophistication is the positive
control, not the attack — a test that cannot catch a known copier is not a test.
And the baselines are themselves the classical generative models for this data,
run under identical conditioning, so the comparison is fair.

**The one line that says "generative model" rather than "predictor":** same
request, different noise, different market.

---

# Talking about the data

The data is a third of this project, and it is where talks go flat. One rule
fixes most of it: **never state a data fact as inventory — state it as a
consequence.** "387 files of option chains" is inventory. "34.7 million rows, and
31,292 of them could not exist" is a finding. Same fact, different job.

Four places the data earns its keep. Use these and recite nothing else.

**1 · It is not a dataset, it is a moving target.** *(slide 4)*

> Forty-two prices a minute sounds like a dataset. It isn't. When the index
> moves, column seven is a different contract than it was a minute ago &mdash;
> so there is nothing stable to learn from until you fix that.

**2 · The audit is a detective story.** *(slide 11)* One number per sentence,
each with a consequence:

> 387 files. 34.7 million chain entries. I screened all of them before modelling
> anything, and 31,292 sat at strikes that cannot exist &mdash; the worst is more
> than six times the index level. NIFTY near 9,500, with a strike around 59,000.
>
> *(pause)*
>
> And it isn't my fetcher. The same wrong strike appears in the call chain **and**
> the put chain at the same minute &mdash; and those are two separate API calls.

That last line is the payoff. Stop before it, and let it land after.

**3 · What can't ship is a decision, not an apology.** *(close)*

> Inference needs 1.6 MB of weights. Training needs tens of gigabytes of option
> chains from my own broker account, which I am not allowed to redistribute. So
> the weights ship and the chains don't &mdash; and I say so rather than blurring
> it.

**4 · The data bites back.** *(slide 7)* March 2020 is the best data moment in
the deck, and it costs you nothing extra: the data was real, and my own rules
called it impossible.

**Two habits.** One number per sentence &mdash; two in a breath and both are
lost. And if a number has no consequence attached to it, cut it: nobody will
remember 819,638 snapshots, and no part of the argument needs them.

---

# Likely questions

**"So how does this answer your problem statement?"** *(the most likely question)*
> It says a generative model can hallucinate and can leak, and a loss curve shows
> neither. I answered it by building the instrument, not by claiming my model is
> clean. Hallucination I could define, because in options it is a theorem — the
> trained generator produces zero impossible paths out of 390, where the
> bootstrap and GARCH both still produce them. Leakage I defined as a copy rate
> against a 5% limit set in advance, and **my model failed it at 6.7%.** So both
> failures are visible now, and one of them is real in my own work.

**"Does any of this generalise outside options?"**
> The method does: take your constraints from theory rather than from the data,
> freeze the test before you look, and measure before you build the fix. The
> specific constraints do not — butterfly convexity is an options fact. I chose
> options because they make "impossible" computable, and that was the point.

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
> On BankNifty, weak response to the regime it is asked for: calm to normal
> raises real volatility 23% and generated volatility 8%. It gets the *shape* of
> volatility right and varies the *level* too little. The NIFTY 2020 model does
> not have this problem — its response matches real data — so I scope the claim
> to the model it applies to rather than to "the generator".
