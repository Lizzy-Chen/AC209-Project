"""Helper functions for the AC209A Group 27 final notebook (cs1090a_ms4_main_group27.ipynb).

Contents
- Data: build or load the Milestone 2 modeling sample.
- Features: column groups, level-frequency features, the Milestone 3 logistic-regression pipeline.
- Models: gradient-boosting factories and the uplift learners (T, S, X, DR, causal forest).
- Cross-fitting: out-of-fold predictions on the training rows and fold-averaged predictions on the test rows.
- Evaluation: inverse-probability-weighted (IPW) uplift, uplift curves, AUUC and the Poisson bootstrap.
"""
import os
import gc
import json
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import StratifiedKFold

SEED = 109
TREAT_FRAC = 0.20                      # share of treated users kept in the Milestone 2 sample
FEATURES = [f'f{i}' for i in range(12)]
CONTINUOUS = ['f0', 'f2', 'f7', 'f10']
CAT_LOW = ['f1', 'f4', 'f5', 'f11']    # <= 200 levels: one-hot in the logistic regression
CAT_HIGH = ['f3', 'f6', 'f8', 'f9']    # > 200 levels: target encoding in the logistic regression
CATEGORICAL = CAT_LOW + CAT_HIGH
FREQ = [f'{c}_freq' for c in CATEGORICAL]
TREE_FEATURES = FEATURES + FREQ        # inputs of every gradient-boosting model
MIN_FREQ = 100


# ----------------------------------------------------------------------------------------------- data
def load_sample(data_dir, seed=SEED, treat_frac=TREAT_FRAC):
    """Load the Milestone 2 sample (all control users + 20% of treated users, 70/30 split).

    If the Parquet file is missing, download the raw Criteo file from Hugging Face and rebuild the sample with
    exactly the Milestone 2 code (same seed, so the rows and the split are identical)."""
    path = os.path.join(data_dir, f'criteo_uplift_ctrl100_treat{int(treat_frac * 100)}_seed{seed}.parquet')
    if os.path.exists(path):
        return pd.read_parquet(path)

    from huggingface_hub import hf_hub_download
    from sklearn.model_selection import train_test_split
    os.makedirs(data_dir, exist_ok=True)
    raw = hf_hub_download(repo_id='criteo/criteo-uplift', filename='criteo-research-uplift-v2.1.csv.gz',
                          repo_type='dataset', local_dir=data_dir)
    dtypes = {c: 'float32' for c in FEATURES} | {c: 'int8' for c in ['treatment', 'conversion', 'visit', 'exposure']}
    full = pd.read_csv(raw, dtype=dtypes)
    ctrl = full[full['treatment'] == 0]
    trt = (full[full['treatment'] == 1].groupby(['visit', 'conversion'], group_keys=False)
           .sample(frac=treat_frac, random_state=seed))
    df = pd.concat([ctrl, trt]).sample(frac=1, random_state=seed).reset_index(drop=True)
    df['sample_weight'] = np.where(df['treatment'] == 1, 1 / treat_frac, 1.0).astype('float32')
    key = df['treatment'].astype(str) + '_' + df['conversion'].astype(str)
    _, test_idx = train_test_split(df.index, test_size=0.30, stratify=key, random_state=seed)
    df['split'] = pd.Categorical(np.where(df.index.isin(test_idx), 'test', 'train'), categories=['train', 'test'])
    df.to_parquet(path, index=False)
    return df


CACHE_REPO = 'LizzyChen/ac209a-group27-cache'   # Hugging Face dataset with the saved model outputs
CACHE_FILES = ['conversion_5fold_oof.parquet', 'conversion_5fold_test.parquet', 'conversion_5fold_cf_importance.json',
               'visit_5fold_oof.parquet', 'visit_5fold_test.parquet', 'hgb_tuning.csv',
               'grouped_permutation_importance.csv']


def download_cache(cache_dir, repo_id=CACHE_REPO):
    """Download any missing saved model outputs (~370 MB) from Hugging Face into `cache_dir`.

    If a download fails, the file stays missing and the notebook retrains the models that produce it (~1 hour)."""
    from huggingface_hub import hf_hub_download
    os.makedirs(cache_dir, exist_ok=True)
    for name in CACHE_FILES:
        if os.path.exists(os.path.join(cache_dir, name)):
            continue
        try:
            hf_hub_download(repo_id=repo_id, filename=name, repo_type='dataset', local_dir=cache_dir)
            print(f'downloaded {name}')
        except Exception as err:
            print(f'could not download {name} ({type(err).__name__}); it will be recomputed')


def add_frequency_features(train, others=()):
    """Add '<feature>_freq' = number of training users at that level, for every categorical feature.

    Counts come from the training rows only; levels unseen in training get 0. No outcome is used."""
    for c in CATEGORICAL:
        counts = train[c].value_counts()
        for d in (train, *others):
            d[f'{c}_freq'] = d[c].map(counts).fillna(0).astype('float32')


def default_counts(df, modes):
    """Number of features at their default (most common training) value, per user."""
    return np.column_stack([df[c].values == modes[c] for c in FEATURES]).sum(axis=1)


# ----------------------------------------------------------------------------------------------- models
class DefaultFlags(BaseEstimator, TransformerMixin):
    """0/1 indicator: is the value equal to the most common value in the fitted data (the hidden missing value)?"""
    def fit(self, X, y=None):
        self.modes_ = pd.DataFrame(X).mode().iloc[0].values
        return self

    def transform(self, X):
        return (np.asarray(X) == self.modes_).astype(float)


def lr_model(C):
    """Milestone 3 baseline: scaling + default flags, one-hot / target encoding, L2 logistic regression."""
    prep = ColumnTransformer([
        ('scale', StandardScaler(), CONTINUOUS),
        ('flag', DefaultFlags(), CONTINUOUS),
        ('onehot', OneHotEncoder(handle_unknown='infrequent_if_exist', min_frequency=MIN_FREQ), CAT_LOW),
        ('target', Pipeline([('encode', TargetEncoder(target_type='binary',
                                                      cv=StratifiedKFold(5, shuffle=True, random_state=SEED))),
                             ('scale', StandardScaler())]), CAT_HIGH),
    ])
    return Pipeline([('prep', prep), ('lr', LogisticRegression(C=C, max_iter=2000))])


# Hyperparameters of the gradient-boosting outcome models; HGB_OUTCOME is overwritten by the tuning step.
HGB_OUTCOME = dict(learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=500, l2_regularization=1.0)
HGB_ASSIGN = dict(learning_rate=0.1, max_leaf_nodes=31, min_samples_leaf=1000, l2_regularization=1.0)
HGB_EFFECT = dict(learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=2000, l2_regularization=1.0)
EARLY = dict(max_iter=1000, early_stopping=True, validation_fraction=0.1, n_iter_no_change=30, random_state=SEED)


def hgb_clf(params=None):
    """Gradient-boosted classifier; the number of trees is chosen by early stopping on 10% of its training rows."""
    return HistGradientBoostingClassifier(**(params or HGB_OUTCOME), **EARLY)


def hgb_reg(params=None):
    """Gradient-boosted regressor for the effect models of the X- and DR-learner."""
    return HistGradientBoostingRegressor(**(params or HGB_EFFECT), **EARLY)


def proba(model, X):
    return model.predict_proba(X)[:, 1]


def inner_nuisance(Xa, y, t, n_splits=2):
    """Out-of-fold mu0(x), mu1(x) and e(x) on the training part, needed by the X- and DR-learner."""
    mu0, mu1, e = np.zeros(len(y)), np.zeros(len(y)), np.zeros(len(y))
    folds = StratifiedKFold(n_splits, shuffle=True, random_state=SEED).split(Xa, 2 * t + y)
    for a, b in folds:
        ta, ya = t[a], y[a]
        mu0[b] = proba(hgb_clf().fit(Xa.iloc[a][ta == 0], ya[ta == 0]), Xa.iloc[b])
        mu1[b] = proba(hgb_clf().fit(Xa.iloc[a][ta == 1], ya[ta == 1]), Xa.iloc[b])
        e[b] = proba(hgb_clf(HGB_ASSIGN).fit(Xa.iloc[a], ta), Xa.iloc[b])
    return mu0, mu1, e


def fit_predict_fold(tr, targets, outcome, with_lr=True, with_cf=True, cf_rows=500_000, lr_C=(1.0, 10.0)):
    """Fit every model on the rows `tr` and predict on each frame in `targets`.

    Returns {target name: {score name: predictions}} and the causal-forest feature importances.
    Scores: e (P(treatment | x) in the sample), p_lr / p_hgb (propensity), T_LR, T_HGB, S, X, DR, CF (uplift)."""
    Xa, y, t = tr[TREE_FEATURES], tr[outcome].values, tr['treatment'].values
    models = {}
    models['e'] = hgb_clf(HGB_ASSIGN).fit(Xa, t)
    models['m0'] = hgb_clf().fit(Xa[t == 0], y[t == 0])
    models['m1'] = hgb_clf().fit(Xa[t == 1], y[t == 1])
    if with_lr:
        models['l0'] = lr_model(lr_C[0]).fit(tr.loc[t == 0, FEATURES], y[t == 0])
        models['l1'] = lr_model(lr_C[1]).fit(tr.loc[t == 1, FEATURES], y[t == 1])

    # S-learner: one model with the treatment indicator as an extra feature
    models['s'] = hgb_clf().fit(Xa.assign(T=t), y)

    # X- and DR-learner need out-of-fold nuisance predictions on the training part
    mu0, mu1, e_in = inner_nuisance(Xa, y, t)
    models['x1'] = hgb_reg().fit(Xa[t == 1], y[t == 1] - mu0[t == 1])        # imputed effect of treated users
    models['x0'] = hgb_reg().fit(Xa[t == 0], mu1[t == 0] - y[t == 0])        # imputed effect of control users
    e_c = np.clip(e_in, 0.05, 0.95)
    pseudo = mu1 - mu0 + t * (y - mu1) / e_c - (1 - t) * (y - mu0) / (1 - e_c)  # doubly robust pseudo-outcome
    models['dr'] = hgb_reg().fit(Xa, pseudo)

    importances = None
    if with_cf:
        from econml.dml import CausalForestDML
        sub = tr.sample(min(cf_rows, len(tr)), random_state=SEED)
        models['cf'] = CausalForestDML(
            model_y=hgb_clf(), model_t=hgb_clf(HGB_ASSIGN), discrete_outcome=True, discrete_treatment=True,
            cv=3, n_estimators=200, min_samples_leaf=500, max_samples=0.2, inference=False,
            random_state=SEED, n_jobs=-1,
        ).fit(sub[outcome].values, sub['treatment'].values, X=sub[TREE_FEATURES].values)
        importances = models['cf'].feature_importances_

    out = {}
    for name, d in targets.items():
        Xd = d[TREE_FEATURES]
        p = {'e': proba(models['e'], Xd), 'p_hgb': proba(models['m0'], Xd)}
        p['T_HGB'] = proba(models['m1'], Xd) - p['p_hgb']
        if with_lr:
            p['p_lr'] = proba(models['l0'], d[FEATURES])
            p['T_LR'] = proba(models['l1'], d[FEATURES]) - p['p_lr']
        p['S'] = proba(models['s'], Xd.assign(T=1)) - proba(models['s'], Xd.assign(T=0))
        p['X'] = p['e'] * models['x0'].predict(Xd) + (1 - p['e']) * models['x1'].predict(Xd)
        p['DR'] = models['dr'].predict(Xd)
        if with_cf:   # predict in batches to limit memory
            p['CF'] = np.concatenate([models['cf'].effect(Xd.values[i:i + 200_000]).ravel()
                                      for i in range(0, len(Xd), 200_000)])
        out[name] = p
    return out, importances


def crossfit(train, test, outcome, cache_dir, recompute=False, n_folds=5, **kwargs):
    """5-fold cross-fitting on the training rows.

    Each fold is predicted by models fit on the other four folds (out-of-fold, OOF). The test rows are predicted by
    all five fold models and the predictions are averaged. Results are cached as Parquet files in `cache_dir`."""
    tag = f'{outcome}_{n_folds}fold'
    f_oof, f_test = (os.path.join(cache_dir, f'{tag}_{s}.parquet') for s in ('oof', 'test'))
    f_imp = os.path.join(cache_dir, f'{tag}_cf_importance.json')
    if not recompute and os.path.exists(f_oof) and os.path.exists(f_test):
        imp = json.load(open(f_imp)) if os.path.exists(f_imp) else None
        return pd.read_parquet(f_oof), pd.read_parquet(f_test), imp

    os.makedirs(cache_dir, exist_ok=True)
    oof, test_parts, imps = {}, [], []
    key = 2 * train['treatment'].values + train[outcome].values
    folds = StratifiedKFold(n_folds, shuffle=True, random_state=SEED).split(train, key)
    for k, (a, b) in enumerate(folds):
        f_fold = os.path.join(cache_dir, f'{tag}_fold{k}.npz')    # each finished fold is saved, so a rerun resumes
        if recompute or not os.path.exists(f_fold):
            preds, imp = fit_predict_fold(train.iloc[a], {'hold': train.iloc[b], 'test': test}, outcome, **kwargs)
            np.savez(f_fold, **{f'hold__{s}': v for s, v in preds['hold'].items()},
                     **{f'test__{s}': v for s, v in preds['test'].items()},
                     **({'imp': imp} if imp is not None else {}))
            del preds
            gc.collect()
        saved = np.load(f_fold)
        for name in saved.files:
            part, _, s = name.partition('__')
            if part == 'hold':
                oof.setdefault(s, np.zeros(len(train)))[b] = saved[name]
        test_parts.append(pd.DataFrame({name.split('__')[1]: saved[name] for name in saved.files
                                        if name.startswith('test__')}))
        if 'imp' in saved.files:
            imps.append(saved['imp'])
        print(f'  fold {k + 1}/{n_folds} done')
    oof = pd.DataFrame(oof)
    oof['fold'] = 0
    for k, (_, b) in enumerate(StratifiedKFold(n_folds, shuffle=True, random_state=SEED).split(train, key)):
        oof.loc[b, 'fold'] = k
    test_pred = sum(test_parts) / n_folds
    oof.to_parquet(f_oof, index=False)
    test_pred.to_parquet(f_test, index=False)
    for k in range(n_folds):                     # the merged files replace the per-fold files
        os.remove(os.path.join(cache_dir, f'{tag}_fold{k}.npz'))
    imp = None
    if imps:
        imp = dict(zip(TREE_FEATURES, np.mean(imps, axis=0).tolist()))
        json.dump(imp, open(f_imp, 'w'))
    return oof, test_pred, imp


# ----------------------------------------------------------------------------------------------- evaluation
def ipw_weights(t, w, e_sample, treat_frac=TREAT_FRAC):
    """Inverse-probability weights for population-level treated-vs-control comparisons.

    e_sample is P(treatment | x) in the sample, where treated users were subsampled at `treat_frac`.
    Its population counterpart has odds e/(1-e) / treat_frac. Treated rows get w / e_pop and control rows
    1 / (1 - e_pop); rates are then weighted means within each group (Hajek estimator)."""
    odds = e_sample / (1 - e_sample) / treat_frac
    e_pop = odds / (1 + odds)
    return np.where(t == 1, w / e_pop, 1 / (1 - e_pop))


class UpliftEvaluator:
    """IPW-weighted incremental conversions for rankings of one set of users (OOF train rows or test rows)."""

    def __init__(self, y, t, w, e_sample, grid=np.linspace(0, 1, 51)[1:], seed=SEED):
        self.y, self.t, self.w = np.asarray(y, float), np.asarray(t, float), np.asarray(w, float)
        self.iw = ipw_weights(self.t, self.w, np.asarray(e_sample, float))
        self.grid = grid
        self.tie = np.random.default_rng(seed).random(len(self.y))   # random tie-breaking with a fixed seed

    def order(self, score):
        """Indices from highest to lowest score."""
        return np.lexsort((self.tie, -np.asarray(score)))

    def _sorted(self, order):
        """Per-ranking arrays in ranked order: treated weight, control weight, outcome, sample weight."""
        return (self.iw[order] * self.t[order], self.iw[order] * (1 - self.t[order]), self.y[order], self.w[order])

    def _prefix_uplift(self, order, counts, points, sorted_arrays=None):
        """Uplift of the top share of users, for every share in `points`, from cumulative sums along the ranking."""
        a1, a0, y, w = self._sorted(order) if sorted_arrays is None else sorted_arrays
        if counts is not None:
            c = counts[order]
            a1, a0, w = a1 * c, a0 * c, w * c
        cs = [np.cumsum(v) for v in (a1 * y, a1, a0 * y, a0)]
        share = np.cumsum(w)
        share /= share[-1]
        k = np.clip(np.searchsorted(share, points, side='right') - 1, 0, len(order) - 1)
        return cs[0][k] / cs[1][k] - cs[2][k] / cs[3][k]

    def rates(self, mask=None, counts=None):
        """IPW conversion rates (treated, control) of the users in `mask`, optionally with bootstrap weights."""
        m = np.ones(len(self.y), bool) if mask is None else mask
        c = np.ones(m.sum()) if counts is None else counts[m]
        a1, a0 = c * self.iw[m] * self.t[m], c * self.iw[m] * (1 - self.t[m])
        return (a1 * self.y[m]).sum() / a1.sum(), (a0 * self.y[m]).sum() / a0.sum()

    def ate(self, mask=None, counts=None):
        """IPW treated-minus-control conversion rate of the users in `mask` (all users by default)."""
        r1, r0 = self.rates(mask, counts)
        return r1 - r0

    def curve(self, score, counts=None, order=None):
        """Incremental conversions per 100,000 users when the top share in `grid` is targeted (starts at 0)."""
        o = self.order(score) if order is None else order
        return np.r_[0.0, self.grid * self._prefix_uplift(o, counts, self.grid) * 1e5]

    def auuc(self, score, counts=None, order=None):
        """Area between the uplift curve and random targeting = average gain over random across all budgets."""
        x = np.r_[0.0, self.grid]
        return np.trapezoid(self.curve(score, counts, order) - x * self.ate(counts=counts) * 1e5, x)

    def per_1000(self, score, budgets, counts=None, order=None):
        """Incremental conversions per 1,000 users targeted, for each budget (share of users targeted)."""
        o = self.order(score) if order is None else order
        return 1000 * self._prefix_uplift(o, counts, np.asarray(budgets))

    def bootstrap(self, scores, budgets, n_boot=200, seed=SEED):
        """Poisson bootstrap with the same resample weights for every ranking (so differences are paired).

        Rankings are held fixed, so the intervals reflect evaluation noise only.
        Returns {score name: {'auuc': array, 'budget': array (n_boot x budgets)}} and the random-targeting ATE."""
        rng = np.random.default_rng(seed)
        orders = {k: self.order(s) for k, s in scores.items()}
        arrays = {k: self._sorted(o) for k, o in orders.items()}
        budgets = np.asarray(budgets)
        points = np.r_[self.grid, budgets]
        x = np.r_[0.0, self.grid]
        out = {k: {'auuc': [], 'budget': []} for k in scores}
        ates = []
        for _ in range(n_boot):
            counts = rng.poisson(1.0, len(self.y)).astype(float)
            ate = self.ate(counts=counts)
            ates.append(ate)
            for k, o in orders.items():
                u = self._prefix_uplift(o, counts, points, arrays[k])   # one pass gives the curve and the budgets
                curve = np.r_[0.0, self.grid * u[:len(self.grid)] * 1e5]
                out[k]['auuc'].append(np.trapezoid(curve - x * ate * 1e5, x))
                out[k]['budget'].append(1000 * u[len(self.grid):])
        for k in out:
            out[k] = {m: np.array(v) for m, v in out[k].items()}
        return out, np.array(ates)


def ci(a, digits=2):
    """95% percentile interval as text."""
    lo, hi = np.percentile(a, [2.5, 97.5])
    return f'{lo:.{digits}f} to {hi:.{digits}f}'


def poisson_counts(n, n_boot, seed=SEED):
    """Poisson-bootstrap resample weights, generated one resample at a time to save memory."""
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        yield rng.poisson(1.0, n).astype(float)
