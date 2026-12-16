# bislab — five BIS case studies that show their work

![CI](https://github.com/ymorningstar/bis-analytics-lab/actions/workflows/ci.yml/badge.svg)
![License: MIT](https://img.shields.io/badge/license-MIT-success)
![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13-success)
![Local-first](https://img.shields.io/badge/local--first-brightgreen)
![Tests](https://img.shields.io/badge/tests-62-brightgreen)

![Live Demo](docs/demo.gif)

*Recorded from a real run: Erlang C staffing and a real FIFO queue simulation from seed 7.*

A reproducible lab for the questions a Business Information Systems desk gets asked in
the same week: which products travel together, how many agents a queue needs, who
deserves credit for a conversion, whether a forecast beats last week, and where an order
gets stuck. Each case generates its own dataset, runs one classical method end to end,
and publishes the numbers next to the assumptions that produced them.

No notebooks, no hidden state, no network calls. `bislab run` takes about 24 seconds on a
laptop and writes six offline HTML files plus five JSON sidecars.

```console
PS> bislab run --out reports
[basket] 40,318 rows in 2104.0 ms
  The miner recovered 6 of 6 planted cross-category pairs. Lift peaks on rare
  combinations (Conditioner + Detergent -> Shampoo, 2.76x), while the largest
  actionable ceiling belongs to Sugar -> Coffee at $6,524.
[support] 5,728 rows in 761.7 ms
  97.0% of tickets get a first response within 20 minutes with 5 agents; the peak
  hour needs 6 agents to hold a 5-minute mean wait. Erlang C's steady-state peak
  wait is 22.1 minutes versus 6.1 minutes actually observed at 16:00 - the daily
  peak is too short-lived to reach equilibrium.
...
wrote reports\index.html (5 case pages)
```

## Why a lab and not a dashboard

Dashboards answer one question with one definition. The interesting BIS work is usually
a disagreement about definitions: sales says last-click, brand says first-click, finance
says the model is overfit, the support manager says five agents are enough because the
average wait is short. Five standalone case studies make those disagreements concrete
because each one keeps its method visible, publishes its error metric, and states the
assumptions that would have to hold for the number to mean anything.

Everything is deterministic from `--seed`. Re-running a case on another machine
reproduces the dataset and therefore the numbers, with timings as the only difference.

## What each case answers

| Slug | Question | Method | Generated rows |
| --- | --- | --- | ---: |
| `basket` | Which products actually move together? | Apriori frequent itemsets, association rules, lift, revenue ceilings | 40,318 |
| `support` | How many agents does the queue actually need? | Erlang C, discrete-event FIFO simulation, staffing search | 5,728 |
| `attribution` | Who deserves credit for a conversion? | First/last/linear/position-based click models and an absorbing Markov chain | 6,000 |
| `demand` | Can a forecast beat the same weekday last week? | Direct multi-horizon HistGradientBoosting versus rolling seasonal naive | 2,190 |
| `process` | Where does an order actually get stuck? | Event-log reconstruction, cycle time, waits, rework, variants, conformance | 20,692 |

The datasets are synthetic but not hand-written: each generator plants structure (six
cross-category pairs, a credit-review queue, channel-specific effects, two years of
seasonality) and the analysis has to rediscover it without being told where to look.

## The pipeline

```mermaid
flowchart LR
    S[seed] --> G[case generator]
    G --> D[(DataFrame)]
    D --> A[analysis engine]
    A --> R[CaseResult]
    R --> H[HTML page<br/>inline CSS and SVG]
    R --> J[JSON sidecar]
    R --> I[index.html]
```

A case is exactly two functions plus a registry entry. The report renderer knows nothing
about baskets or queues; it only knows metrics, tables, one chart, method notes, and
assumptions. That is why five very different methods can share one publication format
without sharing any analytical code.

```text
bis-analytics-lab/
├── src/bislab/
│   ├── cases/
│   │   ├── base.py          # CaseResult, Metric, Table, Chart, CaseSpec
│   │   ├── basket.py        # Apriori + association rules
│   │   ├── support.py       # Erlang C + FIFO queue simulation
│   │   ├── attribution.py   # click models + absorbing Markov chain
│   │   ├── demand.py        # direct multi-horizon forecasting backtest
│   │   ├── process.py       # event-log process mining
│   │   └── __init__.py      # ordered case registry
│   ├── report.py            # standalone HTML renderer + inline SVG charts
│   ├── format.py            # counts, money, percentages, durations
│   └── cli.py               # list / run / generate
├── tests/                   # 62 tests across 8 files
├── examples/                # small CSV extracts of each generated dataset
├── benchmarks/
│   ├── benchmark.py         # measured timings, output sizes, peak memory
│   └── RESULTS.md           # captured results and environment
├── SPEC.md
└── pyproject.toml
```

## Run it

Requires Python 3.12 or newer. There is no package on PyPI yet, so install from the
clone. No environment variables, config files, services, or API keys are involved.

**Windows (PowerShell)**

```powershell
git clone https://github.com/ymorningstar/bis-analytics-lab.git
cd bis-analytics-lab
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
bislab run --out reports
```

**macOS / Linux**

```bash
git clone https://github.com/ymorningstar/bis-analytics-lab.git
cd bis-analytics-lab
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
bislab run --out reports
```

Open `reports/index.html` in any browser. The pages are self-contained: CSS and SVG are
inline, nothing is fetched from a CDN, and the JSON sidecars sit next to the HTML for
pipelines.

Verified locally on Python 3.14.10 with pandas 3.1.2, numpy 2.5.5, and scikit-learn
1.10.0; CI covers 3.12 and 3.13.

**Windows without Python:** tagged builds publish
`bislab-<version>-windows-x64.exe` under
[Releases](https://github.com/ymorningstar/bis-analytics-lab/releases/latest). It is a
PyInstaller one-file CLI with pandas, numpy, and scikit-learn embedded, not an installer,
and it is unsigned, so SmartScreen may warn once. The tag workflow runs the basket case
from the exe and checks that `basket.html` was written before publishing. Verify with
`SHA256SUMS.txt`:

```powershell
certutil -hashfile .\bislab-0.2.0-windows-x64.exe SHA256
.\bislab-0.2.0-windows-x64.exe --version
.\bislab-0.2.0-windows-x64.exe run --case all --out reports
```

## Command surface

### `bislab list`

Prints each case, its dataset contract, and its one-line summary. `--json` emits the
same registry for tooling.

```console
PS> bislab list
bislab 0.1.0 - five BIS case studies
1. basket       Grocery basket affinity
   Apriori itemsets and association rules on 4,000 synthetic grocery baskets.
   dataset: One row per basket item: basket_id, item, category, price_usd.
2. support      Support queue staffing
   Erlang C staffing plus a discrete-event FIFO queue on 30 days of tickets.
   dataset: One row per ticket: ticket_id, opened_at, priority, handle_minutes.
...
```

### `bislab run`

```console
bislab run [--case all|basket|support|attribution|demand|process]
           [--out reports] [--seed 7] [--json]
```

Runs the selected case(s), writes `<slug>.html`, `<slug>.json`, and (when all cases are
selected) `index.html`. `--json` prints the full result payload instead of prose. A
runtime error inside a case exits with code 2 and a one-line message.

### `bislab generate`

```console
bislab generate --case process --out data/events.csv
wrote data\events.csv (20,692 rows, 5 columns) from process
```

Writes the deterministic dataset for one case. Column contracts are listed by
`bislab list`; the files in `examples/` are extracts of these same generators, useful for
inspecting the schema before writing an adapter.

The JSON sidecar is the machine-readable contract:

```json
{
  "slug": "support",
  "headline": "97.0% of tickets get a first response within 20 minutes with 5 agents; ...",
  "metrics": [{"label": "Within 20 minutes", "value": "97.0%", "note": "simulated FIFO queue"}],
  "tables": [{"title": "Wait by hour", "columns": ["Hour", "Tickets", "..."], "rows": [["08:00", "246", "..."]]}],
  "method_notes": ["Offered load is arrivals per hour multiplied by mean handling time ..."],
  "assumptions": ["Agents are identical and pool the queue ..."],
  "rows": 5728,
  "seed": 7,
  "elapsed_ms": 761.7
}
```

(The snippet abbreviates long lists; the real sidecar contains every row.)

## Findings, with the receipts

All numbers below are from seed 7 on the captured run; each report page also includes
the method notes and limits for its own case.

### Basket affinity (40,318 item rows, 4,000 baskets, 30 SKUs)

Apriori at a 1.5% support floor finds 3,962 frequent itemsets and 9,853 rules at 25%
confidence. All six planted pairs (bread/butter, pasta/sauce, coffee/sugar,
shampoo/conditioner, chips/salsa, tea/honey) survive the support floor.

The strongest lift is not the most valuable rule. **Conditioner + Detergent → Shampoo**
reaches 2.76x lift on 3.0% support, while the largest actionable ceiling is
**Sugar → Coffee**: 733 baskets hold sugar without coffee, and at 51.3% confidence the
full-price ceiling is **$6,524**. Lift answers "is this surprising?"; the ceiling answers
"is this worth acting on?" The report ranks both, plus a support-threshold sweep showing
that raising the floor from 1.5% to 4.0% still leaves 2,048 itemsets and 5,773 rules.

### Support staffing (5,728 tickets over 30 days)

Five agents cover 190.9 tickets per day with a 12-hour shift; 97.0% of tickets get a
first response within 20 minutes, the median wait is 0.0 minutes, the mean is 3.2
minutes, and the 90th percentile is 11.4 minutes. The peak hour (16:00) needs **6
agents** to hold a 5-minute mean wait — one more agent, or **+4,380 annualised
agent-hours** if that peak requirement were staffed every day of the year.

The case does not take Erlang C on faith. A stationary M/M/c simulation at the peak rate
gives a 25.0-minute mean wait against the formula's 22.1; the lognormal-service variant
gives 15.1. The 30-day simulation shows only 6.1 minutes in the same clock hour because
a one-hour peak is a transient, not an equilibrium. Erlang C is conservative here, which
is the right bias for an SLA decision and is why the report shows all four rows.

### Attribution (6,000 journeys, five models)

Conversion rate is 29.0% and attributed revenue is $106,518 against $12,200 of media
spend. Last-click gives Paid search $35,011; Markov removal-effect attribution gives it
$28,421, a **6.2-point** shift away from the last click and toward social, display,
affiliate, and direct. Blended paid ROI moves from 7.80x under last-click to **7.68x**
under Markov, and email is the strongest paid channel at **15.38x** because it is cheap
relative to its attributed revenue.

The Markov chain is fitted on observed transitions and reported next to its own implied
conversion probability (29.0%, matching the empirical rate). Removal is deliberately
mass-loss, not renormalised substitution: the report explains the difference and why the
renormalised variant assigns zero to four channels in this synthetic mix.

### Demand backtest (730 days × 3 stores)

The direct multi-horizon gradient-boosting model reaches **WAPE 0.137** against the
rolling seasonal-naive baseline's **0.258**, a **46.8%** reduction across three 28-day
rolling origins. Fold-level WAPE is 0.119 / 0.148 / 0.145 versus 0.230 / 0.251 / 0.293.
The per-store view keeps the same ordering (model 0.121–0.150, baseline 0.240–0.293),
and the next 28-day forecast is 9,242 units, 3.3–5.5% below each store's last 28 days.

Feature rows only use data at or before the forecast origin; the baseline uses the last
observed value for the target weekday strictly before the origin, never actuals inside
the window. The test suite checks both properties.

### Process mining (2,500 orders, 20,692 events)

Median order-to-cash cycle time is **11.6 hours**, P90 is 38.6 hours, and throughput is
27.8 orders per day. **Credit check** is the bottleneck at 6.8 hours per occurrence,
40.2% of all waiting time; the second-largest wait is invoice at 5.3 hours, largely the
payment queue behind it. **24.6%** of orders revisit an activity (credit review or
invoice correction), six distinct variants exist, and **68.1%** follow the exact happy
path at a 10.5-hour median. Reviewed orders take 41.8 hours — 3.98x the happy path.

## Ways analysts actually use this

**1. Sanity-check a promotion before funding it.** Run `bislab run --case basket`, open
`basket.html`, and read the ceiling table. Sugar → Coffee is the biggest single-item
opportunity at $6,524 — but the ceiling assumes every qualifying basket adopts coffee at
full price, so treat it as the size of the prize, not a forecast. The support sweep shows
the rule survives up to a 4% floor, which is the evidence that it is not a rare-item
artifact. Then ask for a holdout test, because lift is association, not causation.

**2. Push back on a staffing target with the right arithmetic.** Run
`bislab run --case support`. If someone quotes "the average wait is three minutes" as
proof that five agents are enough, show them the hour table: 16:00 and 17:00 carry the
P90 waits (16.8 and 19.9 minutes) and the 94.5%/90.0% SLA hours. The staffing search
turns that into six agents at the peak; the annualised figure shows why staffing the peak
all day is a different (and much more expensive) decision than scheduling around it.

**3. Settle a last-click versus brand argument with named assumptions.** Run
`bislab run --case attribution` and compare the Paid search and Social columns. Last-click
credits search with $35,011 and social with $20,844; Markov moves $6,590 of that credit
from search to the rest of the mix. Neither number is causal. The report says so, shows
the chain's implied conversion rate, and leaves the honest next step to the reader:
an incrementality experiment, not a bigger attribution model.

**4. Gate a forecast before it reaches a planner.** Run `bislab run --case demand` and
read the fold table rather than the headline. The model beats the seasonal naive in all
three folds, but the gap narrows to 10.3 points in the middle fold, and the forward
forecast is 3.3–5.5% below the last 28 days. A team can adopt the model while keeping the
baseline as a fallback gate: if live WAPE ever exceeds seasonal naive for two consecutive
windows, the deployment is not earning its complexity.

**5. Find the bottleneck without buying mining software.** Run
`bislab run --case process` and open the wait table. Credit check owns 40.2% of waiting
time and 380 of 2,500 orders go through it twice. That is enough evidence to scope a
credit-review redesign before committing to a process-mining platform.

## Measured cost

From `benchmarks/RESULTS.md`, measured on Windows 11 with an Intel Core 5 210H, Python
3.14.10, pandas 3.1.2, numpy 2.5.5, scikit-learn 1.10.0:

| Case | Rows | Generate (ms) | Analysis (ms) | HTML (KB) |
| --- | ---: | ---: | ---: | ---: |
| basket | 40,318 | 1,198.6 | 2,153.8 | 15.9 |
| support | 5,728 | 707.4 | 1,172.4 | 17.4 |
| attribution | 6,000 | 1,439.3 | 1,473.1 | 14.3 |
| demand | 2,190 | 98.2 | 16,792.8 | 20.9 |
| process | 20,692 | 1,760.8 | 2,180.5 | 14.4 |

Rendering all five pages plus the index takes 18.2 ms; total analysis time is 23.77 s;
peak process working set is 192.2 MB. Demand dominates because it trains four
gradient-boosting models; the rest of the lab is seconds. Reproduce with:

```powershell
python benchmarks/benchmark.py
```

## Where the numbers stop being trustworthy

- **All data is synthetic.** The generators plant effects and the methods recover them.
  Nothing here validates performance on a real retailer, desk, or factory. The value is
  the method, the reporting, and the tests — not the specific dollar figures.
- **Basket ceilings are upper bounds.** They assume every qualifying basket adopts the
  consequent at full price. No response rate, cannibalisation, or promotion cost is
  modelled. Lift is an association measure, not a causal effect.
- **Attribution is model-relative.** Removal effects answer "how much does conversion
  depend on paths through this channel in the observed graph", not "what happens if we
  switch it off". Spend is fixed and assumed independent of the journey mix. With six
  i.i.d.-sampled channels, the synthetic mix is friendlier than real campaign data.
- **Erlang C assumes exponential service and a stationary arrival rate.** The report
  shows the lognormal and transient variants precisely because those assumptions fail in
  a real desk. Priority routing, agent skill differences, breaks, and abandonment are not
  modelled.
- **The demand backtest is short.** Three 28-day folds are enough to rank a model against
  a baseline on this generator, not enough to certify it for a planning system. The
  generator's noise is multiplicative and homoscedastic in logs; real intermittent demand
  is harder.
- **Process mining sees only the log.** There is no resource, cost, or cancellation data,
  and the gap after an event mixes handling time with queue time. The bottleneck ranking
  is by mean wait per occurrence, which is a choice — total contribution is a different
  question.
- **Timings are machine-specific.** They were measured once under the conditions above;
  expect a few percent of variance between runs and larger differences on other hardware.

## Working on the lab

```console
pytest -q                 # 62 tests, all passing locally
ruff check .              # clean
mypy src                  # strict, clean
python benchmarks/benchmark.py
```

The suite covers the algorithms on hand-computed examples (Erlang C for one server,
Apriori on a four-basket log, Markov removal on a two-channel chain, WAPE and MAPE,
event reconstruction), generator determinism, leakage checks for forecasting features,
HTML escaping, chart shape validation, and the CLI including error exit codes. CI runs
lint, type check, tests, and a CLI smoke test on Python 3.12 and 3.13.

## FAQ

**Does it phone home?** No. There is no networking code, no telemetry, and no external
asset in the reports.

**Can I point a case at my own CSV?** Not through the CLI yet. The `generate` datasets and
`examples/` files document the schemas each analysis expects; adapting them is the natural
next feature. Until then, treat the lab as a method reference and a schema contract.

**Why is the demand case so much slower?** It fits four models over about 58,000
supervised rows. Caching was deliberately avoided so the benchmark measures the work.

**Why are support median waits zero when mean waits are 3.2 minutes?** Five agents cover
65% of the day's load; most tickets start immediately, and the mean is pulled by the
concentrated 11:00 and 15:00–17:00 peaks. That shape is the point of the case.

**Why does the Markov model not renormalise removed channels?** Renormalising answers
"what if buyers substituted another channel", which in this mix assigns zero to four of
six channels. The report uses mass-loss removal to measure dependence and explains the
trade-off in its method notes rather than hiding it.

**Why no charting library?** The reports are meant to survive being emailed, opened on an
air-gapped machine, and archived. Inline SVG with no JavaScript also keeps the HTML small
(14–21 KB per page) and the rendering time trivial.

**Can I get the same numbers on another machine?** Yes for the data and analysis; seeds
are fixed and every generator uses `numpy.random.default_rng`. Timings will differ.

## License

MIT © 2026 Youssif Abdelfattah
