# Measured benchmarks

Every number below was produced by `python benchmarks/benchmark.py` on the machine
described here. Nothing is copied from a template or estimated.

## Environment

- Windows 11 Pro 10.0.26300, Intel Core 5 210H, 15.6 GB RAM
- Python 3.14.10, pandas 3.1.2, numpy 2.5.5, scikit-learn 1.10.0
- Single process, single thread, no GPU

## Results (seed 7)

| Case | Rows | Generate (ms) | Analysis (ms) | HTML (KB) |
| --- | ---: | ---: | ---: | ---: |
| basket | 40,318 | 1,198.6 | 2,153.8 | 15.9 |
| support | 5,728 | 707.4 | 1,172.4 | 17.4 |
| attribution | 6,000 | 1,439.3 | 1,473.1 | 14.3 |
| demand | 2,190 | 98.2 | 16,792.8 | 20.9 |
| process | 20,692 | 1,760.8 | 2,180.5 | 14.4 |

- Rendering all five HTML pages plus the index: **18.2 ms** (index 6.0 KB).
- Total analysis time: **23.77 s**.
- Peak process working set: **192.2 MB** (process-wide, includes the interpreter,
  pandas, numpy, scikit-learn, and all five datasets).

## How to read this

- `Generate` builds the deterministic dataset for the case; `Analysis` calls
  `run(seed)`, which regenerates the dataset and then performs the full analysis
  (mining, queue simulation, Markov fitting, model training, or trace reconstruction).
  Generation is therefore counted inside the analysis column by design.
- Demand dominates because it fits four gradient-boosting models (three rolling-origin
  folds plus the forward model) over roughly 58,000 supervised rows. That is real model
  training, not a lookup table.
- Basket timing includes mining 4,000 baskets at a 1.5% support floor, which yields
  3,962 frequent itemsets and 9,853 rules kept at 25% confidence.
- HTML sizes are the self-contained report pages (inline CSS and SVG, no external
  assets). The JSON sidecars are similar in size to the pages.

## Reproduce

```powershell
python benchmarks/benchmark.py
```

or, for machine-readable output:

```powershell
python benchmarks/benchmark.py --json
```

Timings move by a few percent between runs; the demand fit is the most variable
because it is the longest computation.
