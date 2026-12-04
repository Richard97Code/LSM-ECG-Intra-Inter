"""Analyse E2 paired differences using fold means, variance components and corrected resampled t-tests.
Inputs: ZIP archive or directory containing the 120 paired-arm E2 predictions.
Outputs: CSV summaries, Holm-adjusted p-values and confidence intervals (default: E2_analysis/).
"""

import argparse
import io
import re
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t as student_t

SEEDS = [11, 23, 42, 77, 101]
METRICS = ['Overall accuracy', 'Balanced accuracy', 'Macro F1', 'MCC',
           'F1 (N)', 'F1 (SVEB)', 'F1 (VEB)', 'Se (SVEB)', 'Se (VEB)']
PATTERN = re.compile(r'E3_(intra|inter)_L(\d+)_F(\d+)\.npz$')


def load_predictions(source):

    data = {}
    def add(name, raw):
        match = PATTERN.fullmatch(Path(name).name)
        if match is None:
            return
        protocol, seed, fold = match.groups()
        key = (protocol, int(seed), int(fold))
        if key in data:
            raise ValueError(f'Duplicate run: {key}')
        with np.load(io.BytesIO(raw), allow_pickle=False) as f:
            data[key] = tuple(np.asarray(f[k]) for k in ('y_true', 'y_pred', 'patient'))
    if source.is_dir():
        for path in source.rglob('*.npz'):
            if PATTERN.fullmatch(path.name):
                add(path.name, path.read_bytes())
    else:
        with zipfile.ZipFile(source) as archive:
            for name in archive.namelist():
                if PATTERN.fullmatch(Path(name).name):
                    add(name, archive.read(name))
    expected = {(p, s, f) for p in ('intra', 'inter') for s in SEEDS for f in range(12)}
    if set(data) != expected:
        raise ValueError(f'Incomplete/unexpected runs: missing={expected-set(data)}, extra={set(data)-expected}')
    return data


def scores(yt, yp):
    if yt.ndim != 1 or yp.shape != yt.shape or not np.isin(yt, [0,1,2]).all() or not np.isin(yp, [0,1,2]).all():
        raise ValueError('Invalid reference or predicted labels')
    cm = np.bincount(3 * yt.astype(int) + yp.astype(int), minlength=9).reshape(3,3).astype(float)
    r, c, diag = cm.sum(1), cm.sum(0), cm.diagonal()
    n = cm.sum()
    recall = np.divide(diag, r, out=np.zeros(3), where=r != 0)
    f1 = np.divide(2*diag, r+c, out=np.zeros(3), where=(r+c) != 0)
    denom = np.sqrt((n*n - c@c)*(n*n - r@r))
    mcc = (n*diag.sum()-r@c)/denom if denom else 0.0
    return dict(zip(METRICS, [diag.sum()/n, recall.mean(), f1.mean(), mcc, *f1, recall[1], recall[2]]))


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(1, np.maximum.accumulate(p[order]*(len(p)-np.arange(len(p)))))
    return adjusted


def variance_components(matrix):


    nf, ns = matrix.shape
    grand = matrix.mean()
    fold = matrix.mean(1)
    seed = matrix.mean(0)
    ms_fold = ns*np.sum((fold-grand)**2)/(nf-1)
    ms_seed = nf*np.sum((seed-grand)**2)/(ns-1)
    ms_res = np.sum((matrix-fold[:,None]-seed[None,:]+grand)**2)/((nf-1)*(ns-1))
    v = np.array([max(0,(ms_fold-ms_res)/ns), max(0,(ms_seed-ms_res)/nf), ms_res])
    return v, 100*v/v.sum() if v.sum() else np.zeros(3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--out', type=Path, default=Path('E2_analysis'))
    args = parser.parse_args()
    data = load_predictions(args.source)
    runs, pairs = [], []
    for fold in range(12):
        for seed in SEEDS:
            base = dict(repetition=fold//4+1, fold_in_rep=fold%4+1,
                        fold_global=fold, liquid_seed=seed)
            a = data['intra',seed,fold]
            b = data['inter',seed,fold]
            if not np.array_equal(a[0],b[0]) or not np.array_equal(a[2],b[2]):
                raise ValueError(f'Evaluation labels/records differ: fold {fold}, seed {seed}')
            s = {}
            for protocol, (yt,yp,patient) in [('intra',a),('inter',b)]:
                s[protocol] = scores(yt,yp)
                runs.append(dict(**base, protocol=protocol, eval_beats=len(yt), **s[protocol]))
            row = dict(**base, eval_beats=len(a[0]))
            for m in METRICS:
                for protocol in ('intra','inter'):
                    row[f'{m} {protocol}'] = s[protocol][m]
                row[f'{m} delta'] = s['intra'][m]-s['inter'][m]
            pairs.append(row)
    runs, pairs = pd.DataFrame(runs), pd.DataFrame(pairs)

    fold = pairs.drop(columns='liquid_seed').groupby(['repetition','fold_in_rep','fold_global'],as_index=False).mean()
    summary, components = [], []
    for m in METRICS:
        d = fold[f'{m} delta'].to_numpy()
        mean, sd = d.mean(), d.std(ddof=1)
        se = sd*np.sqrt(1/12 + 1/3)
        statistic = mean/se if se else (np.sign(mean)*np.inf if mean else 0.)
        p = 2*student_t.sf(abs(statistic),11)
        margin = student_t.ppf(.975,11)*se
        summary.append({'metric':m,'intra_mean':fold[f'{m} intra'].mean(),
                        'intra_sd':fold[f'{m} intra'].std(ddof=1),
                        'inter_mean':fold[f'{m} inter'].mean(),
                        'inter_sd':fold[f'{m} inter'].std(ddof=1),
                        'mean_delta':mean,'sd_delta':sd,'corrected_se':se,'t':statistic,
                        'df':11,'p':p,'ci95_low':mean-margin,'ci95_high':mean+margin,
                        'positive_folds':int((d>0).sum())})
        v, percent = variance_components(pairs.pivot(index='fold_global',columns='liquid_seed',values=f'{m} delta').to_numpy())
        components.append(dict(metric=m,fold_variance=v[0],seed_variance=v[1],residual_variance=v[2],
                               fold_percent=percent[0],seed_percent=percent[1],residual_percent=percent[2]))
    summary = pd.DataFrame(summary)
    summary['p_holm'] = holm(summary['p'])
    args.out.mkdir(parents=True,exist_ok=True)
    for name, frame in [('E2_01_all_runs_120',runs),('E2_02_paired_60',pairs),('E2_03_by_fold_12',fold),
                        ('E2_04_by_seed_5',pairs.groupby('liquid_seed',as_index=False)[[f'{m} delta' for m in METRICS]].mean()),
                        ('E2_corrected_test',summary),('E2_variance_components',pd.DataFrame(components)),
                        ('E2_by_repetition',fold.groupby('repetition',as_index=False)[[f'{m} delta' for m in METRICS]].mean())]:
        frame.to_csv(args.out/f'{name}.csv',index=False)
    print(summary[['metric','mean_delta','ci95_low','ci95_high','p_holm']].to_string(index=False,float_format=lambda x:f'{x:.6f}'))
    print(pd.DataFrame(components)[['metric','fold_percent','seed_percent','residual_percent']].to_string(index=False))
    print('Confidence intervals are individual (unadjusted); Holm applies to p-values only.')

if __name__ == '__main__':
    main()
