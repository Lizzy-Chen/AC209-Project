# Are We Targeting the Wrong Customers? Propensity vs. Incrementality in Marketing

AC209A final project, Group 27 (Lizzy Chen, Shu Chen, Hermosa Huang, Stella Liang). We use randomized advertising
experiments to ask whether the customers most likely to convert are also the customers that advertising most
influences, and whether targeting by estimated uplift produces more incremental conversions than targeting by
conversion propensity under a fixed budget.

**Main finding so far (MS3 baseline):** ads raise conversion by about the same proportion (~40%) for every type of
user, so the users most likely to convert are also the ones ads help most in absolute terms. With logistic-regression
T-learners, uplift targeting shows no detectable difference from propensity targeting.

## Data

**Criteo Uplift Prediction Dataset v2.1** (Diemert et al., AdKDD 2018; benchmark paper: Diemert et al., 2021,
[arXiv:2111.10106](https://arxiv.org/abs/2111.10106), PDF in `reference/`)
- Source: https://ailab.criteo.com/criteo-uplift-prediction-dataset/
- Download: https://huggingface.co/datasets/criteo/criteo-uplift (license CC BY-NC-SA 4.0)
- 13,979,592 rows × 16 columns; 311 MB compressed, 3.25 GB uncompressed
- One row = one user in a randomized incrementality test: 12 anonymized features (`f0`–`f11`),
  `treatment` (random assignment), `exposure`, `visit`, `conversion`

The raw data is not stored in the repository; the MS2 notebook downloads it to `data/` on first run.
The modeling sample used from MS3 on (`data/criteo_uplift_ctrl100_treat20_seed109.parquet`: all control users and
20% of treated users, with a 70/30 train/test split) is committed, so the MS3 notebook runs without the raw data.

## Setup

Requires Python 3.11.

```bash
uv venv .venv --python 3.11
source .venv/bin/activate
uv pip install -r requirements.txt
python -m ipykernel install --user --name ac209a-project --display-name "ac209a-project (3.11.11)"
```

Without `uv`: `python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`, then the
`ipykernel install` line above.

In VS Code or Jupyter, select the `ac209a-project` kernel.
- `E2_MS2_data_wrangling.ipynb` takes about one minute (after the download) and needs roughly 4 GB of RAM.
- `E2_MS3_eda_baseline.ipynb` takes about 10 minutes, mostly for the bootstrap confidence intervals and the
  sensitivity grid.

## Repository structure

```
.
├── E2_MS2_data_wrangling.ipynb   # MS2: download, validation, cleaning, sampling
├── E2_MS3_eda_baseline.ipynb     # MS3: EDA, T-learner baseline, results on validation, modeling pipeline
├── requirements.txt              # pinned Python dependencies
├── CHANGELOG.md                  # log of changes; add an entry for every change
├── reference/                    # papers we cite (Diemert et al., 2021)
├── docs/                         # proposals, milestone instructions, presentation PDFs
└── data/                         # git-ignored except the modeling sample
    ├── criteo-research-uplift-v2.1.csv.gz             # raw data (downloaded by the MS2 notebook)
    ├── criteo_uplift_ctrl100_treat20_seed109.parquet  # modeling sample (committed)
    ├── figures/                                       # MS2 figures
    └── figures_ms3/                                   # MS3 figures
```

## Contributing

Pull before you start (`git pull --rebase`), add an entry to [CHANGELOG.md](CHANGELOG.md) for every change you make
(date, name, what and why), and commit with a clear message. Notebooks do not merge well, so avoid editing the same
notebook at the same time; if `git pull` reports a notebook conflict, do not resolve it by hand.

## Milestones

| Milestone | Deliverables | Status |
|---|---|---|
| MS1 | Project proposal | Done |
| MS2 | Data wrangling notebook, revised proposal, slides | Done |
| MS3 | EDA and baseline notebook, slides | Presented; notebook and slides to submit |
| MS4 | Final report (PDF), 6-minute video, main notebook | Due Dec 10, 9:59pm ET |
