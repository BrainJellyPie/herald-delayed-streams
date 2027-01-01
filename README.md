# HERALD

Reference implementation of HERALD (hazard-informed early release and label propagation under delays), a wrapper
for probabilistic stream classifiers under class-dependent label delays.

## Contents

| File | Purpose |
|---|---|
| `delays.py`, `delay_laws.py` | Delay regimes R0, R1, R2, further delay laws (feature-dependent, long-tailed, missing, and changing), and the online competing-risks survival tracker |
| `herald.py`, `herald_config.py` | HERALD (censoring posterior, fresh expert, evidence-gated release, IPW expert weighting) and its hyperparameters |
| `runner.py`, `pools.py` | Prequential evaluation with delayed labels, stream learners, delay strategies, and pools of learners |
| `make_jobs.py`, `grid_run.py` | Main comparison with 18 methods |
| `make_test_jobs.py`, `run_tests.py` | Ablation, early labels, thresholds, delay laws, wrapper study, and streams with natural delays |
| `prep_data.py`, `prep_drives.py`, `prep_lendingclub.py`, `make_dev.py` | Conversion of the public streams, the hard drive streams, and the loan stream, and the synthetic development streams |
| `analyze.py`, `stream_statistics.py`, `stats_util.py` | Tables and statistics of the main comparison |
| `test_results.py`, `components.py`, `delay_changes.py`, `natural_streams.py`, `rare_metrics.py`, `mechanism.py` | Results of the further tests |
| `cost.py` | Memory and throughput |

## Setup

```
pip install -r requirements.txt
```

## Data

All data streams are publicly available from the sources cited in the paper. Convert them with

```
python prep_data.py <raw_dir> data/npz
python prep_drives.py <folder with the daily records> data/npz
python prep_lendingclub.py <lending_club_csv> data/npz/lendingclub.npz
python make_dev.py data/dev
```

The folder of the converted streams can be set with the environment variable `HERALD_DATA` (default `data/npz`).

## Experiments

Main comparison:

```
python make_jobs.py main jobs_main.json
python grid_run.py jobs_main.json results/test 0 1
python analyze.py results/test
python stream_statistics.py results/test
```

Ablation, sensitivity tests, wrapper study, and natural delays:

```
python make_test_jobs.py core jobs_core.json 1,2,3
python run_tests.py jobs_core.json results/tests 0 1
python test_results.py ablation 1,2,3
python components.py
```

`make_test_jobs.py` also accepts `early`, `thresholds`, `laws`, `features`, `tails`, `changes`, `wrapper`, and `natural`.
The tables are printed by `test_results.py`, `delay_changes.py`, and `natural_streams.py`. The last two arguments of
`grid_run.py` and `run_tests.py` split a job list into parts (index of the part and number of parts).
