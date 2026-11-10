# Are We Targeting the Wrong Customers? Propensity vs. Incrementality in Marketing

AC209A final project. We use randomized advertising experiments to ask whether the customers most likely to
convert are also the customers that advertising most influences, and whether targeting by estimated uplift
produces more incremental conversions than targeting by conversion propensity under a fixed budget.

## Data

**Criteo Uplift Prediction Dataset v2.1** (Diemert et al., AdKDD 2018)
- Source: https://ailab.criteo.com/criteo-uplift-prediction-dataset/
- Download: https://huggingface.co/datasets/criteo/criteo-uplift (license CC BY-NC-SA 4.0)
- 13,979,592 rows × 16 columns; 311 MB compressed, 3.25 GB uncompressed
- One row = one user in a randomized incrementality test: 12 anonymized features (`f0`–`f11`),
  `treatment` (random assignment), `exposure`, `visit`, `conversion`

The data is not stored in the repository. The notebook downloads it to `data/` on first run.

## Setup

Requires Python 3.11.

```bash
uv venv .venv --python 3.11
source .venv/bin/activate
uv pip install -r requirements.txt
```

Without `uv`: `python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`.

In VS Code, open the notebook and select the `.venv` kernel. Running the full notebook takes about one minute
and requires roughly 4 GB of RAM.

## Repository structure

```
.
├── E2_MS2_data_wrangling.ipynb   # MS2: download, validation, cleaning, sampling
├── requirements.txt              # pinned Python dependencies
├── CHANGELOG.md                  # log of changes; add an entry for every change
├── docs/                         # proposals, milestone instructions, slides
│   ├── Original_Proposal.pdf     # initial project proposal
│   └── Milestone.md              # MS2 instructions
└── data/                         # git-ignored; created by the notebook
    ├── criteo-research-uplift-v2.1.csv.gz        # raw data
    ├── criteo_uplift_ctrl100_treat20_seed109.parquet  # cleaned modeling sample
    └── figures/                                  # figures used in the slides
```

## Contributing

Add an entry to [CHANGELOG.md](CHANGELOG.md) for every change you make (date, name, what and why), and commit
with a clear message.

## Milestones

| Milestone | Deliverables | Status |
|---|---|---|
| MS1 | Project proposal | Done |
| MS2 | Data wrangling notebook, revised proposal, slides | In progress (due Nov 13) |
| MS3 | EDA and baseline model | Not started |
