# HERALD

Reference implementation of HERALD (hazard-informed early release and label propagation under delays), a wrapper
for probabilistic stream classifiers under class-dependent label delays.

## Contents

| File | Purpose |
|---|---|
| `delays.py` | Delay regimes R0, R1, R2 and their variants, and the online competing-risks survival tracker |
| `herald.py` | HERALD: censoring posterior, fresh expert, evidence-gated release, and IPW expert weighting |
| `herald_config.py` | Hyperparameters used on all test streams |
| `runner.py` | Prequential runner with delayed labels, stream learners, and the delay strategies used as baselines |
| `pools.py` | Pools of stream learners combined by delayed Hedge |
| `make_jobs.py`, `grid_run.py` | Job lists and the driver for the main comparison, ablation, wrapper study, sensitivity tests, and the loan stream |
| `prep_data.py`, `prep_lendingclub.py`, `make_dev.py` | Conversion of the public streams, the Lending Club stream, and the synthetic development streams |
| `analyze.py`, `stats_util.py`, `stream_level_tests.py`, `mechanism.py` | Aggregation, statistical tests, and the analysis of the components |
| `build_figdata.py`, `plot_from_npy.py`, `figstyle.py`, `fig_method.py` | Figures |

## Setup

```
pip install -r requirements.txt
```

## Data

The nine test streams (Elec2, Weather, Covtype, Airlines, Outdoor, Rialto, and the three INSECTS streams) and the
Lending Club loan data are publicly available from the sources cited in the paper. Convert them with

```
python prep_data.py <raw_dir> data/npz
python prep_lendingclub.py <lending_club_csv> data/npz/lendingclub.npz
python make_dev.py data/dev
```

The path of the converted streams can be set with the environment variable `HERALD_DATA` (default `data/npz`).

## Experiments

```
python make_jobs.py main jobs_main.json
python grid_run.py jobs_main.json results/test 0 1
python analyze.py results/test
python mechanism.py results/test
python build_figdata.py results/test
python plot_from_npy.py results/test figs main,mech,sens,plug,real,cap
python fig_method.py figs
```

`make_jobs.py` also accepts `ablation`, `plugin`, `sweep`, `real`, and `extra`. The last two arguments of
`grid_run.py` split a job list into parallel workers (worker index and number of workers).
