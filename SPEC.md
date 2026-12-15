# SPEC — bis-analytics-lab

**Five self-contained Business Information Systems case studies. Each one generates its
own deterministic dataset, runs a real analytical method, prints measured results, and
renders a publication-style HTML page with methodology and assumptions.**

## Why five cases in one lab

BIS analysts are routinely asked to compare methods, not just produce one number. A basket
rule with lift 1.2, a Markov attribution model, an Erlang C staffing plan, a backtested
demand forecast, and a process-mining bottleneck all require different mathematics. Putting
them in one reproducible lab makes the differences visible and forces every assumption to
be written down next to its result.

Each case is independent: its own generator, analysis function, report section, tests, and
method notes. There is no shared "dashboard" hiding the definitions.

## Case 1 — Grocery basket affinity

- Generator: 4,000 grocery baskets over 30 SKUs, with planted cross-category pairs
  (bread-butter, pasta-sauce, coffee-sugar, shampoo-conditioner, chips-salsa, tea-honey)
  and category-base-rate noise.
- Method: Apriori frequent-itemset mining (support threshold 1.5%, maximum size 3),
  association rules with confidence and lift.
- Output: transaction/item counts, frequent itemsets, strongest rules by lift, and the
  addressable basket value for the top rule (baskets containing A but not B times B's
  price). The addressable value is a ceiling, not a forecast.
- Verification: the planted pairs must be recovered as high-lift rules.

## Case 2 — Support queue and staffing

- Generator: 30 days of tickets with a weekday/hour arrival profile, priority mix, and
  lognormal handling times, served by a fixed agent count.
- Method: time-varying offered load, Erlang C wait probability and average speed of
  answer, a discrete-event M/M/c simulation for a working day, and a staffing search for
  the minimum agents meeting a first-response SLA at the peak hour.
- Output: ticket volume, SLA attainment from simulation, average and 90th-percentile wait,
  current vs required peak agents, and annualised agent-hour delta.
- Verification: the simulation's average wait must sit near the Erlang C prediction for the
  same load and agent count; known single-server Erlang C identities are tested.

## Case 3 — Multi-touch attribution

- Generator: 6,000 user journeys across six channels with planted channel effects and a
  conversion outcome at the end of each journey.
- Methods: last-click, first-click, linear, position-based (40/40/20), and
  absorbing-Markov removal-effect attribution. The Markov chain includes start, channel,
  conversion, and null states; removal effect is the relative drop in conversion
  probability when journeys through a channel stop before conversion.
- Output: conversions, attributed conversions and revenue per model, channel spend, ROI,
  and a comparison table.
- Verification: Markov conversion probability is computed from the transition matrix;
  removal effects are non-negative; attributed weights normalise to one.

## Case 4 — Demand forecasting backtest

- Generator: two years of daily unit sales for three stores with trend, weekly and annual
  seasonality, promotions, and noise.
- Methods: seasonal-naive baseline (same weekday last week) vs a HistGradientBoosting model
  on lagged and calendar features. Rolling-origin backtest with 28-day horizons over the
  final 90 days.
- Output: WAPE and MAPE per model, improvement, per-store errors, and a 28-day forward
  forecast total. No metric is computed on rows used to fit that fold.
- Verification: lag features never reference the forecast day; the seasonal-naive
  implementation is checked on a hand-built series; WAPE formula is unit-tested.

## Case 5 — Order-to-cash process mining

- Generator: 2,500 orders flowing through order received, credit check, pick, pack, ship,
  invoice, payment, and close, with a planted credit-check bottleneck, rework loops on
  invoice correction, and a minority of expedited variants.
- Methods: event-log reconstruction per case, cycle-time distribution, activity duration
  and waiting-time ranking, rework detection (repeated activities), variant discovery, and
  conformance to the happy path.
- Output: median/P90 cycle time, bottleneck activity, rework rate, variant count, happy-path
  conformance, and throughput per working day.
- Verification: a hand-built log with a known slow activity must identify it as the
  bottleneck; repeated activities must be counted as rework.

## Report contract

Every case produces a `CaseResult`:

- title, subtitle, and a short "question" statement;
- 3-6 metric cards (label, value, note);
- zero or more tables (title, columns, rows);
- one inline SVG chart where it clarifies the result;
- method notes and explicit assumptions;
- the dataset row count and seed.

`bislab run` writes one HTML page per case plus an index that links them, and a JSON
sidecar per case for pipelines. Pages are self-contained (inline CSS/SVG, no external
assets) and escape all data-derived text.

## CLI

```
bislab list [--json]
bislab run [--case all|basket|support|attribution|demand|process]
           [--out reports] [--seed 7] [--json]
bislab generate --case ... --out data/case.csv [--seed 7] [--json]
bislab --version
```

`generate` writes a CSV that can be reloaded by future work; `run` analyses freshly
generated data with the requested seed. Every command supports `--json`; errors exit 2.

## Non-goals

- No real company data, PII, or scraped sources.
- No causal claims: attribution removal effects and basket lift are model-relative.
- No production scheduler or campaign system.
- No deep learning; the case studies are deliberately classical and auditable.
- No claim that the synthetic generators reproduce any specific retailer, support desk, or
  factory.
