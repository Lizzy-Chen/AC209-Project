"""Compact versions of the notebook figures for the report (readable at single-column width).

Reads the cached predictions in ./data/cache (run the main notebook first) and writes PNGs to ./report_figures/.
Usage: python make_report_figures.py
"""
import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import ms4_utils as U

OUT = './report_figures'
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({
    'figure.dpi': 150, 'savefig.dpi': 300, 'font.size': 10, 'axes.labelsize': 10, 'axes.titlesize': 10,
    'xtick.labelsize': 9, 'ytick.labelsize': 9, 'legend.fontsize': 8.5,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.grid': True, 'grid.color': '#e4e3df', 'grid.linewidth': 0.6, 'axes.axisbelow': True,
})
COLOR = {'p_hgb': '#eb6834', 'p_lr': '#f2a57a', 'T_LR': '#9bbbe6', 'T_HGB': '#5a93d8', 'S': '#7f6cc4', 'X': '#1f5faf',
         'DR': '#2e9e8f', 'CF': '#c2410c', 'Random': '#8a8a85', 'Treatment': '#2a78d6', 'Control': '#eb6834',
         'Default': '#8a8a85'}
LABEL = {'p_hgb': 'Propensity (boosting)', 'p_lr': 'Propensity (logistic)', 'T_LR': 'T-learner, logistic (MS3)',
         'T_HGB': 'T-learner, boosting', 'S': 'S-learner', 'X': 'X-learner', 'DR': 'DR-learner', 'CF': 'Causal forest'}
BUDGETS = [0.1, 0.2, 0.3]


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), bbox_inches='tight')
    plt.close(fig)


df = U.load_sample('./data')
train = df[df['split'] == 'train'].reset_index(drop=True)
test = df[df['split'] == 'test'].reset_index(drop=True)
del df
modes = {c: train[c].mode().iloc[0] for c in U.FEATURES}
train['n_default'] = U.default_counts(train, modes)

oof = pd.read_parquet('./data/cache/conversion_5fold_oof.parquet')
test_pred = pd.read_parquet('./data/cache/conversion_5fold_test.parquet')
test_v = pd.read_parquet('./data/cache/visit_5fold_test.parquet')
ev_oof = U.UpliftEvaluator(train['conversion'], train['treatment'], train['sample_weight'], oof['e'])
ev_test = U.UpliftEvaluator(test['conversion'], test['treatment'], test['sample_weight'], test_pred['e'])
ev_vt = U.UpliftEvaluator(test['visit'], test['treatment'], test['sample_weight'], test_v['e'])

# ---- relative lift by number of defaults (EDA)
rows = []
for k in np.unique(train['n_default']):
    g = train[train['n_default'] == k]
    pt = g.loc[g['treatment'] == 1, 'conversion'].mean()
    pc = g.loc[g['treatment'] == 0, 'conversion'].mean()
    se = np.sqrt(pt * (1 - pt) / (g['treatment'] == 1).sum() + pc * (1 - pc) / (g['treatment'] == 0).sum())
    rows.append({'k': k, 'share': g['sample_weight'].sum() / train['sample_weight'].sum(),
                 'pc': 100 * pc, 'u': 100 * (pt - pc), 'ci': 196 * se, 'rel': (pt - pc) / pc})
nd = pd.DataFrame(rows).set_index('k')
rel = np.average(nd['rel'], weights=nd['share'] * nd['pc'])
fig, ax = plt.subplots(figsize=(6, 3.6))
ax.errorbar(nd['pc'], nd['u'], yerr=nd['ci'], fmt='none', ecolor='#999', capsize=2)
ax.scatter(nd['pc'], nd['u'], s=1200 * nd['share'] + 15, color=COLOR['Treatment'], alpha=0.8, zorder=3)
for k, r in nd.iterrows():
    ax.annotate(str(k), (r['pc'], r['u']), xytext=(5, 3), textcoords='offset points', fontsize=8)
xs = np.geomspace(nd['pc'].min(), nd['pc'].max(), 100)
ax.plot(xs, rel * xs, ls='--', color=COLOR['Default'], label=f'constant relative lift ({rel:.0%})')
ax.set_xscale('log')
ax.axhline(0, color='#333', lw=0.8)
ax.set_xlabel('Conversion rate without ads (%, log scale)')
ax.set_ylabel('Uplift (percentage points)')
ax.legend(frameon=False, loc='upper left')
save(fig, 'relative_lift.png')

# ---- default values (EDA, appendix)
ctrl = train[train['treatment'] == 0]
fig, axes = plt.subplots(2, 2, figsize=(6, 4.4), sharey=True)
for ax, c in zip(axes.ravel(), U.CONTINUOUS):
    d = (ctrl[c] == modes[c]).values
    q = pd.qcut(ctrl.loc[~d, c], 5, labels=[f'Q{i}' for i in range(1, 6)])
    r = pd.Series({'default': ctrl.loc[d, 'conversion'].mean(),
                   **ctrl.loc[~d, 'conversion'].groupby(q, observed=True).mean().to_dict()})
    ax.bar(r.index, 100 * r.values, color=[COLOR['Default']] + [COLOR['Control']] * 5)
    ax.set_yscale('log')
    ax.set_title(f'{c} (default: {(train[c] == modes[c]).mean():.0%} of users)')
for ax in axes[:, 0]:
    ax.set_ylabel('Conversion without ads (%)')
save(fig, 'default_values.png')


def curves(ev, preds, scores, name, outcome):
    x = np.r_[0, ev.grid]
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for s in scores:
        ax.plot(100 * x, ev.curve(preds[s]), lw=2 if s in ('p_hgb', 'S') else 1.3, color=COLOR[s],
                label=f'{LABEL[s]} (AUUC {ev.auuc(preds[s]):.1f})')
    ax.plot(100 * x, x * ev.ate() * 1e5, ls='--', color=COLOR['Random'], label='Random')
    for b in BUDGETS:
        ax.axvline(100 * b, color='#bbb', lw=0.8, ls=':')
    ax.set_xlabel('Users targeted (% of population, highest score first)')
    ax.set_ylabel(f'Incremental {outcome}\nper 100,000 users')
    ax.legend(frameon=False, loc='lower right')
    save(fig, name)


curves(ev_test, test_pred, ['p_hgb', 'T_LR', 'S'], 'uplift_curves_test.png', 'conversions')
curves(ev_vt, test_v, ['p_hgb', 'T_HGB', 'S', 'X', 'DR'], 'uplift_curves_visit_test.png', 'visits')
curves(ev_oof, oof, ['p_hgb', 'T_LR', 'T_HGB', 'S', 'X', 'DR', 'CF'], 'uplift_curves_oof.png', 'conversions')

# ---- Q1 deciles (test)
order = ev_test.order(-test_pred['p_hgb'].values)
share = np.cumsum(ev_test.w[order]) / ev_test.w.sum()
dec = np.empty(len(order), int)
dec[order] = np.minimum((share * 10 - 1e-9).astype(int), 9) + 1
boot = np.array([[ev_test.ate(dec == d, c) for d in range(1, 11)] for c in U.poisson_counts(len(test), 200)])
obs = np.array([ev_test.ate(dec == d) for d in range(1, 11)])
pred = np.array([np.average(test_pred.loc[dec == d, 'S'], weights=ev_test.w[dec == d]) for d in range(1, 11)])
lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
fig, ax = plt.subplots(figsize=(6, 3.4))
ax.bar(range(1, 11), 100 * obs, yerr=[100 * (obs - lo), 100 * (hi - obs)], color=COLOR['Treatment'], alpha=0.85,
       capsize=2, label='observed uplift (95% CI)')
ax.plot(range(1, 11), 100 * pred, 'o-', color='#333', ms=4, label='mean predicted uplift (S-learner)')
ax.axhline(0, color='#333', lw=0.8)
ax.set_xticks(range(1, 11))
ax.set_xlabel('Decile of predicted propensity (1 = lowest, 10 = highest)')
ax.set_ylabel('Uplift (percentage points)')
ax.legend(frameon=False, loc='upper left')
save(fig, 'q1_deciles_test.png')

# ---- calibration of the propensity models (appendix)
from sklearn.calibration import calibration_curve
c_mask = (train['treatment'] == 0).values
fig, ax = plt.subplots(figsize=(4.6, 3.8))
for col in ['p_lr', 'p_hgb']:
    o, p = calibration_curve(train.loc[c_mask, 'conversion'], oof.loc[c_mask, col], n_bins=20, strategy='quantile')
    ax.plot(p, np.where(o > 0, o, np.nan), 'o-', ms=3.5, color=COLOR[col], label=LABEL[col])
ax.plot([1e-5, 0.5], [1e-5, 0.5], 'k--', lw=0.8, label='perfect calibration')
ax.set_xscale('log'); ax.set_yscale('log')
ax.set_xlabel('Mean predicted probability'); ax.set_ylabel('Observed conversion rate')
ax.legend(frameon=False)
save(fig, 'propensity_calibration.png')

# ---- feature importance (appendix)
perm = pd.read_csv('./data/cache/grouped_permutation_importance.csv').groupby('feature')['increase'].agg(['mean', 'std'])
cf = pd.Series(json.load(open('./data/cache/conversion_5fold_cf_importance.json')))
cf = cf.groupby(lambda f: f.replace('_freq', '')).sum()
imp = pd.DataFrame({'p': perm['mean'], 'cf': cf}).reindex(U.FEATURES).sort_values('p')
fig, axes = plt.subplots(1, 2, figsize=(6.2, 3.6), sharey=True)
axes[0].barh(imp.index, 1000 * imp['p'], xerr=1000 * perm.loc[imp.index, 'std'], color=COLOR['p_hgb'])
axes[0].set_xlabel('Log-loss increase when shuffled (×10⁻³)')
axes[0].set_title('Propensity model')
axes[1].barh(imp.index, imp['cf'], color=COLOR['CF'])
axes[1].set_xlabel('Share of split importance')
axes[1].set_title('Causal forest (uplift)')
save(fig, 'feature_importance.png')
print('figures written to', OUT)
