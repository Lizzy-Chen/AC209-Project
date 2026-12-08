# Changelog

Record every change to the notebook, data pipeline or project files here, newest first.
Include the date, your name, what changed, and why. Keep entries short; details belong in the notebook.

Template:

```
## YYYY-MM-DD — Name
- **File / section:** what changed. Why.
```

---
## 2026-12-08 — Shu
- **make_report_figures.py (new):** makes the report figures from the cached predictions. Setup in the notebook now says how to run it.
  
## 2026-12-08 — Lizzy
- **Cache on Hugging Face:** uploaded the seven `data/cache/` files from the final run (~370 MB, too large for the 50 MB Canvas zip) to the public dataset [LizzyChen/ac209a-group27-cache](https://huggingface.co/datasets/LizzyChen/ac209a-group27-cache). Checked that the files match the saved notebook output (shapes and summary statistics).
- **ms4_utils.py:** new `download_cache()` downloads any missing cache file; if a download fails, the notebook retrains as before.
- **cs1090a_ms4_main_group27.ipynb, Setup:** the setup cell calls `U.download_cache(CACHE_DIR)` when `RECOMPUTE = False`; the text now says where the cache comes from instead of "submitted with this notebook". No results changed.
- **README.md:** same cache note; main finding reworded to "across coarse user groups, ~40% on average" to match the notebook.
- **cs1090a_ms4_main_group27.ipynb, text only:** run-on explanation and result cells (Sections 2, 3.1–3.3, 4.2–4.4, 5.2, 5.3, 6.2, 6.3, 7.1, 7.2, 8 and the Summary's can/cannot claim) rewritten as short bullets; same numbers and claims. The four Q3 segments are now defined in 6.3. "pp" written out as "percentage points"; "~40%" changed to "~39%" to match the figure and the report. New Section 10, References and use of AI (required by the MS4 citation policy). Also: semicolons split into separate sentences, "**Result.**" → "**Result:**" with each result stated directly, formulas written in LaTeX ($e(x)$, $\tau(x)$, $p(x)$, IPW weights), and references to earlier milestones kept only for the baseline and the data sample. A final pass replaced "~" with "about" in prose, turned fragments into sentences (Section 8, Summary), made a few terms precise (5.1 heading and stratified estimate, 5.3 CI wording, 7.1 features), and changed the title to match the report ("Propensity versus Uplift Targeting in Online Advertising", also in README.md). 4.2 now describes the Milestone 3 baseline (logistic T-learner, its preprocessing and penalties) so a reader new to the project knows what the final models are compared with. No code or outputs changed.
- **Check:** moved `data/cache/` aside and ran the notebook end to end: all seven files downloaded (identical checksums), no errors, and every table and printed number matches the saved notebook.

## 2026-12-08 — Hermosa
- **cs1090a_ms4_main_group27.ipynb, 5.1:** merged the IPW diagnostics into one cell under a proper heading: one weights/ESS table plus a printed max |SMD| line (0.036 → 0.001). Dropped the 16-row SMD table and bar plot (every bar far below 0.1, so they added little) and stopped the cell overwriting the global `t`. Same numbers as before.
- **Header, 7.2 result, Summary:** reworded "similar relative lift (~40%) for every user" to "across coarse user groups, on average", and 7.2's "real uplift beyond propensity" to an exploratory finding (five learners compared; baseline propensity can still differ between halves), matching the 7.2 intro.
- **6.1:** added a paired CI for S-learner vs. MS3 baseline (AUUC −2.0 to 7.8; top 10% −0.20 to +0.96 per 1,000), which the text called "not significant" without showing it. Stated the Q2 result as a bound: at a 10% budget uplift targeting is at most ~9% better and at most ~3% worse than propensity. The bound also appears in the Summary.
- **5.3:** X-learner "slightly worse" → "borderline worse" (CI upper bound 0.0).
- **Final run:** Restart and Run All with `RECOMPUTE = False` (cache) so the saved notebook comes from one clean run (the setup cell had no execution count, and the cross-fitting cells still showed fold output from the retraining run).

## 2026-12-08 — Stella
- **cs1090a_ms4_main_group27.ipynb, 5.1:** added IPW weight diagnostics, effective sample sizes, and a before/after feature-balance table and plot. Maximum absolute SMD across checked features decreases from 0.0362 to 0.0012; ESS retains 99.41% of control and 99.99% of treatment users.
- **6.1 and 7.2:** softened the overfitting conclusion and clarified that within-decile relative-lift comparisons are exploratory because baseline propensity may still differ between groups.
- **Validation:** completed a local run with `RECOMPUTE = True` to retrain all models and regenerate outputs, including the IPW diagnostics. Reset `RECOMPUTE = False` afterward to reuse the local cache.

## 2026-12-07 — Hermosa
- **cs1090a_ms4_main_group27.ipynb (text only, no code or outputs changed):** Setup cell now lists the cache files submitted with the notebook, says that a missing cache file triggers retraining (~1 hour), and gives the Python versions (3.11 or 3.13; final run 3.13). Visits gain corrected from "about 25%" to 27–29% (OOF 60.7 vs. 47.7, test 58.5 vs. 45.2) in the header, Section 8 and the summary. 7.2 notes it uses 100 bootstrap resamples.
- **requirements.txt:** pinned `scipy==1.17.1`; noted Python 3.11 or 3.13.
- **Final run:** Restart and Run All from an empty cache rebuilt all seven cache files in `data/cache/` (~370 MB) and the figures in `data/figures_ms4/`. Every number matches the earlier run, so no text changed. Setup cell, README and requirements now say the final run used Python 3.11. Checked that the pinned set installs on both.
- **README.md:** MS4 run instructions (main notebook, `ms4_utils.py`, `data/cache/`, run times), MS4 main finding, MS4 files in the structure, milestone table.

## 2026-12-06 — Shu
- **cs1090a_ms4_main_group27.ipynb + ms4_utils.py (new, MS4 stage one):** final modeling notebook. 5-fold cross-fitting on the train rows, IPW evaluation with a boosted assignment model, boosted propensity model, uplift learners (T-learner logistic/boosting, S-, X-, DR-learner, causal forest via EconML), model selection on OOF AUUC, one-time test evaluation (Q1–Q3), feature importance, relative-lift test, and visits as a robustness outcome. Trained predictions are cached in `data/cache/` (`RECOMPUTE = False` loads them).
- **requirements.txt:** added `econml==0.17.1` and `scipy` for MS4.

## 2026-12-05 — Shu
- **E2_MS3_eda_baseline.ipynb, 5.7:** added where the baseline does well, where it does poorly, and what changes next (MS3 Results requirement). 5.2: clarified that the comparison uses the same validation users.


## 2026-12-05 — Lizzy

- **E2_MS3_eda_baseline.ipynb, Section 5 order:** results now follow the question order: 5.3 Q1, 5.4 Q2, 5.5 stability of the uplift ranking (the `C` sensitivity, previously inside 5.3, now its own subsection), 5.6 Q3, 5.7 summary. Q1 comes first because it explains the Q2 result. The ranking helpers moved to the start of 5.3. Cross-references and the contents list updated.
- **TF references:** replaced "TF comment / suggestion" with "Milestone 2 feedback" throughout the notebook and the slide deck (no instructor names).
- **Notebook wording:** "pp" written out as "percentage points" in text, table columns and axis labels; question headings capitalized ("Q1: Are …").
- **README.md:** updated for MS3/MS4: group and main finding, committed modeling sample, kernel setup, MS3 notebook run time, repository structure (MS3 notebook, `reference/`, `figures_ms3/`), contributing rules for notebooks, milestone table.
- **docs/MS3 Presentation — Group 27.pptx:** slide 5 balance row updated to the weighted result (2 points, not 4.2 pp); "strata" → "groups" on slides 5 and 16; slide 5, 6 and 9 speaker notes updated; slide 2 agenda wording fixed (Milestone 2 feedback, conversion without ads, "no detectable difference"); figure cards on slides 11, 12 and 14 now line up with the right-hand column.
- **Wording:** "strata" replaced by "groups" (by number of defaults) to match the slides; 3.5 intro and result rewritten in those terms, with the effect on the plan shortened to point to Section 6. Shorter 3.2 (f4 note), 3.3 (default finding split into trend / exception / solution), 3.4 and 4.4 bullets. Fixed 59% vs. 60% and "key finding for Q1 and Q2". Removed a repeated bullet in 3.1 and a minor tie note in Q3; 4.1 reasons merged into three bullets. 3.5 intro and result shortened (about 400 → 280 words).
- **3.5 code:** removed the unused z-score grid left after the significance stars were dropped. No numbers changed.

## 2026-12-04 — Lizzy

- **E2_MS3_eda_baseline.ipynb, 3.3:** stated that the section uses control users only and how the value groups are built. Added a table showing that the default is the minimum of all four continuous features (not only f2 and f10) and converts 5–280× less than Q1. Added conversion by level size, which shows that smaller categorical levels convert more in every feature. Supports the default flags, pooling and the planned level-frequency feature.
- **E2_MS3_eda_baseline.ipynb, 5.1:** added a check that refits both models without the default flags. Validation log-loss rises by 6–8%, which confirms the flags are needed. `make_model` gained a `flags` argument for this check only.
- **E2_MS3_eda_baseline.ipynb, 3.5:** control-share gaps are now weighted by `sample_weight`. They were computed on the sample, where the control share is 47% instead of 15% because only 20% of treated users are kept, which roughly doubled the gaps (largest 5.7 → 2.7 pp, within small strata 4.2 → 2.0 pp). The z-tests and the conclusion are unchanged. The figure now says percentage points, labels columns "at default / not default" with each group's control share, and drops the |z| > 3 stars (z stays in the summary table), because with millions of users even tiny gaps are significant. The likely reason now cites Diemert et al. (2021, Section 3): the tests had different treatment ratios and were subsampled to one ratio for v2, but their check used 300 samples, so small remaining differences are only visible at our scale.
- **E2_MS3_eda_baseline.ipynb, 3.7 and 4.3:** updated the wording of the default-value and rare-level findings to match.

## 2026-12-04 — Hermosa

- **E2_MS3_eda_baseline.ipynb, 5.3:** Q2 conclusion reworded from "does not produce more" to "no detectable difference", with the minimum detectable difference (~15% at a 10% budget, 569 control conversions in validation). Added a note that the bootstrap holds rankings fixed, so it omits model uncertainty.
- **5.3 (new cells):** bootstrap 95% CIs for AUUC and for the uplift − propensity difference (−3.8, CI −12.8 to 2.8). The AUUC gap was previously reported without an interval.
- **4.4:** noted that the treatment model's C = 10 is the edge of the grid and why a wider grid would not matter (log-loss flat).
- **5.6 and 6:** Q2 summary row updated to match; added 5-fold cross-fitting on all train rows to the final evaluation plan for narrower CIs.
- **Cleanup:** removed the "Stage 0 draft" line from the header, the unused `pc_str`, and TF first-name references.

## 2026-12-03 — Lizzy

- **E2_MS3_eda_baseline.ipynb, 3.1:** added a check against Table 2 of Diemert et al. (2021, arXiv:2111.10106). Our split into 4 continuous and 8 categorical features matches the paper exactly. Responds to the TF comment on feature types.
- **E2_MS3_eda_baseline.ipynb, 3.2:** noted that f4 has 260 levels in the full data but 182 in our training rows. One-hot encoding is kept because only 22 levels remain after pooling, and the encoding is chosen from training rows only.

## 2026-11-28 — Shu

- **E2_MS3_eda_baseline.ipynb (new, Stage 0):** first complete MS3 notebook, for group review. EDA (feature types, rare levels, control rate by feature, effect of ads by subgroup, TF check of control share within strata, correlations), baseline T-learner with two logistic regressions (mixed one-hot / target encoding, default flags), results on a fixed 80/20 fit/validation split of the train rows (Q1–Q3 with bootstrap CIs, sensitivity to `C`), and the modeling pipeline. Reads the MS2 parquet from `data/`; test rows are not used.

## 2026-11-10 — Hermosa

- **Setup (1):** moved the `ate()` helper here so it can be used in 5.4. Removed leftover size comments in Section 2.
- **Notebook 5.4 (duplicates):** added a code cell that reproduces every number quoted in the decision (distinct vectors, largest group, mixed groups, conversions among duplicates, keep-vs-drop ATE). The figures were stated but not computed in the notebook.
- **Notebook 5.6:** added why accuracy is uninformative, calibration as a metric, and no SMOTE.
- **Notebook 5.8:** added that treated-but-unexposed users convert below control, which is direct evidence that exposure is selected.
- **Notebook 5.9 / 5.9.1 (new):** reworded the conclusion (AUC 0.508 is statistically above 0.5 and matches the lower control share among high converters) and added a post-stratified ATE check.
- **Notebook 6:** added a shared 70/30 train/test `split` column, stratified by treatment × conversion, so every member evaluates on the same users. Cleaned table is now 18 columns.
- **Notebook 6.1 (new):** one-table summary of all cleaning decisions (reusable as a slide).
- **Notebook 7:** added test-set definition, how incremental conversions are computed with the 53% treatment share, and how tied scores are handled.


## 2026-11-10 — Lizzy

- **Environment:** added `.venv` (Python 3.11, git-ignored) and `requirements.txt` with pinned versions, so all members run the same package versions.
- **README.md:** added project summary, data source, setup instructions and repository structure.
- **CHANGELOG.md:** added this file.
- **Notebook 5.4 (duplicates):** added the decision to keep duplicate rows. Checked on the full data that they are distinct users with identical features; dropping them would remove mostly treatment non-converters and inflate the ATE by about 36%.
- **Notebook 5.5 (unusual values):** added the decision to keep all values (no outliers inconsistent with the rest of the distribution; the IQR rule does not apply to 8 features dominated by one value).
- **Notebook 5.5.1 (new):** added a check for hidden missing values. Paired features (f0/f6, f2/f8, f4/f10, f5/f7) take their dominant value for exactly the same users; the dominant value is strongly associated with lower conversion and a smaller ATE, so it is kept and encoded with indicators for linear models. Noted a slight treatment-control imbalance among non-default users.
- **Notebook 5.7 (feature scale):** added the decision to standardize inside a `Pipeline` for logistic regression and kNN only.
- **Notebook 5.10 and 6 (sampling):** changed from a uniform 20% sample to all control users + a stratified 20% of treatment users (4.47M rows, 4,063 vs 813 control conversions). Control conversions are the bottleneck for the propensity model and uplift evaluation. Added a `sample_weight` column (1 control, 5 treatment) for pooled statistics; within-group rates and the ATE match the full data. Output file renamed to `criteo_uplift_ctrl100_treat20_seed109.parquet`; `SAMPLE_FRAC` replaced by `TREAT_FRAC` in Setup.
- **Notebook (all text):** rewrote all markdown cells to be concise and consistent, each check followed by its result or decision; added result cells for Sections 3, 4, 5.1–5.3, 5.6, 5.8 and 5.9, which previously had no stated conclusion; added a Canvas group number placeholder to the header.
- **Notebook 7 (new):** added the revised project question, split into three measurable parts (propensity–uplift alignment, budget-constrained targeting comparison, four-segment description), with definitions and what changed from the original proposal.
- **docs/:** created a folder for non-code documents; moved `Original_Proposal.pdf` and `Milestone.md` into it. The revised proposal and slides will go here.

## 2026-11-09 — Shu Chen

Created the initial MS2 data wrangling notebook (`E2_MS2_data_wrangling.ipynb`):

- **Setup (1):** Colab / local data paths, fixed seed (109), plotting style.
- **Getting the data (2):** download of v2.1 from Criteo's Hugging Face account (the original Azure link is dead); chose v2.1 over v1 because of the leak described in Criteo's erratum; reported file size (311 MB compressed, 3.25 GB uncompressed).
- **Loading (3):** memory-efficient dtypes (727 MB in pandas); verified row count, visit rate, conversion rate and treatment ratio against Criteo's official figures.
- **Understanding the data (4):** row definition, column dictionary, data types, summary statistics.
- **Cleaning checks (5.1–5.7):** missing values, binary values, logical consistency (no exposed control users, no conversion without visit), duplicates, feature profiles and histograms, class imbalance with ATE and 95% CIs, feature scales.
- **Leakage (5.8):** excluded `exposure` and `visit` as predictors, with evidence of selection bias in `exposure`.
- **Randomization check (5.9):** standardized mean differences and a treatment-prediction classifier (ROC-AUC 0.508).
- **Sampling (5.10) and output (6):** 20% sample stratified by treatment × visit × conversion; saved as Parquet; figures saved to `data/figures/`.
