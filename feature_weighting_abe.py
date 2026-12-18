"""Replication script for
"An Empirical Comparison of Feature Weighting Methods for Analogy-Based Software Effort Estimation" (CSOC 2027).

Runs A1 (no weighting), A2 (correlation), A3 (PCA + correlation) and A4 (mutual information) with
k = 3 analogies, weighted Euclidean distance and leave-one-out cross-validation, and the statistics of Section 3.6.

Usage:
    pip install -r requirements.txt
    python feature_weighting_abe.py                 # Desharnais and NASA93 from OpenML
    python feature_weighting_abe.py --cocomo81 data/cocomo81.arff   # also COCOMO81 from a local PROMISE file
"""
import argparse, io, json, os, re
import numpy as np, pandas as pd
from scipy.io import arff
from scipy.stats import wilcoxon, rankdata
from sklearn.decomposition import PCA
from sklearn.feature_selection import mutual_info_regression

DRIVERS = ['rely','data','cplx','time','stor','virt','turn','acap','aexp','pcap','vexp','lexp','modp','tool','sced']
ORD = {'vl': 1, 'l': 2, 'n': 3, 'h': 4, 'vh': 5, 'xh': 6}

def read_arff(path):
    raw = re.sub(r'%.*', '', open(path, encoding='utf-8', errors='ignore').read())
    d, _ = arff.loadarff(io.StringIO(raw)); df = pd.DataFrame(d)
    for c in df.columns:
        if df[c].dtype == object: df[c] = df[c].str.decode('utf-8')
    return df

def openml_frame(did):
    import openml
    X, _, _, _ = openml.datasets.get_dataset(did, download_data=True).get_data(dataset_format='dataframe')
    return X

def col(df, name):
    m = {c.lower().replace('_', ''): c for c in df.columns}; return m[name.lower().replace('_', '')]

def prep_desharnais(d):
    """Section 3.2: drop the 4 projects with missing values (-1), 7 predictors, Language one-hot."""
    d = d[(d[col(d, 'TeamExp')].astype(float) != -1) & (d[col(d, 'ManagerExp')].astype(float) != -1)].reset_index(drop=True)
    num = [col(d, c) for c in ['TeamExp', 'ManagerExp', 'Transactions', 'Entities', 'Adjustment', 'PointsAjust']]
    lang = pd.get_dummies(d[col(d, 'Language')].astype(float).astype(int).astype(str), prefix='Lang').astype(float)
    return pd.concat([d[num].astype(float), lang], axis=1), d[col(d, 'Effort')].astype(float).values

def prep_nasa93(n):
    """Section 3.1: 19 predictors = 15 cost drivers (ordinal 1-6), size, cat2/forg/mode (one-hot) -> 35 columns."""
    tgt = col(n, 'act_effort'); drop = [col(n, x) for x in ['recordnumber', 'projectname', 'center', 'year']]
    pred = [x for x in n.columns if x not in drop + [tgt]]; parts = []
    for x in pred:
        s = n[x]
        if x.lower() in DRIVERS and not pd.api.types.is_numeric_dtype(s):
            parts.append(s.astype(str).str.lower().map(ORD).astype(float).rename(x))
        elif pd.api.types.is_numeric_dtype(s):
            parts.append(s.astype(float).rename(x))
        else:
            parts.append(pd.get_dummies(s.astype(str), prefix=x).astype(float))
    return pd.concat(parts, axis=1), n[tgt].astype(float).values

def prep_cocomo81(c):
    """All 16 predictors (15 effort multipliers + size); effort = 'actual'."""
    tgt = [x for x in c.columns if x.lower() in ('actual', 'act_effort', 'effort')][0]
    return c.drop(columns=[tgt]).astype(float), c[tgt].astype(float).values

def loocv(X, y, method, k=3):
    X = np.asarray(X, float); y = np.asarray(y, float); n = len(y)
    pred = np.zeros(n); base = np.zeros(n)
    for t in range(n):
        tr = np.arange(n) != t
        Xtr, xte, ytr = X[tr], X[t], y[tr]
        mn, mx = Xtr.min(0), Xtr.max(0); rg = np.where(mx - mn == 0, 1, mx - mn)
        A, b = (Xtr - mn) / rg, (xte - mn) / rg
        if method == 'A3':
            p = PCA(n_components=min(A.shape)).fit(A); A, b = p.transform(A), p.transform(b[None])[0]
        if method == 'A1':
            w = np.ones(A.shape[1])
        elif method in ('A2', 'A3'):
            r = np.array([np.corrcoef(A[:, i], ytr)[0, 1] if A[:, i].std() > 0 else 0 for i in range(A.shape[1])])
            r = np.nan_to_num(np.abs(r)); w = r / r.sum()
        else:
            mi = mutual_info_regression(A, ytr, n_neighbors=3, random_state=42); w = mi / mi.sum()
        dist = np.sqrt((((A - b) * w) ** 2).sum(1))
        pred[t] = ytr[np.argsort(dist, kind='stable')[:k]].mean(); base[t] = ytr.mean()
    ae = np.abs(y - pred); mae0 = np.abs(y - base).mean()
    return ae, dict(MAE=ae.mean(), Pred25=100 * np.mean(ae / y <= 0.25), SA=1 - ae.mean() / mae0)

def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for i, j in enumerate(o):
        run = max(run, (m - i) * p[j]); adj[j] = min(1, run)
    return adj

def rank_biserial(e1, ew):
    d = e1 - ew; d = d[d != 0]; r = rankdata(np.abs(d))
    rp, rm = r[d > 0].sum(), r[d < 0].sum(); return (rp - rm) / (rp + rm)

def boot_ci(e1, ew, B=10000, seed=42):
    rng = np.random.default_rng(seed); diff = ew - e1; n = len(diff)
    means = diff[rng.integers(0, n, (B, n))].mean(1); return np.percentile(means, [2.5, 97.5])

def analyse(name, X, y):
    errs, acc = {}, {}
    for m in ('A1', 'A2', 'A3', 'A4'):
        errs[m], acc[m] = loocv(X, y, m)
    praw = [wilcoxon(errs['A1'], errs[m], alternative='two-sided').pvalue for m in ('A2', 'A3', 'A4')]
    padj = holm(praw); stats = {}
    for i, m in enumerate(('A2', 'A3', 'A4')):
        stats[m] = dict(dMAE=acc[m]['MAE'] - acc['A1']['MAE'], CI=boot_ci(errs['A1'], errs[m]).tolist(),
                        p_raw=praw[i], p_holm=padj[i], r_rb=rank_biserial(errs['A1'], errs[m]))
    return errs, acc, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--desharnais', help='local ARFF instead of OpenML 1117')
    ap.add_argument('--nasa93', help='local ARFF instead of OpenML 1076')
    ap.add_argument('--cocomo81', help='local PROMISE ARFF (not available on OpenML)')
    ap.add_argument('--out', default='results')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    data = {'Desharnais': prep_desharnais(read_arff(a.desharnais) if a.desharnais else openml_frame(1117)),
            'NASA93': prep_nasa93(read_arff(a.nasa93) if a.nasa93 else openml_frame(1076))}
    if a.cocomo81:
        data['COCOMO81'] = prep_cocomo81(read_arff(a.cocomo81))
    rows, stats = [], []
    for name, (X, y) in data.items():
        errs, acc, st = analyse(name, X, y)
        pd.DataFrame(errs).to_csv(f'{a.out}/{name.lower()}_abs_errors.csv', index=False)
        for m in acc:
            rows.append(dict(dataset=name, method=m, MAE=round(acc[m]['MAE'], 2), Pred25=round(acc[m]['Pred25'], 2), SA=round(acc[m]['SA'], 3)))
        for m in st:
            s = st[m]; stats.append(dict(dataset=name, comparison=f'{m} vs A1', dMAE=round(s['dMAE'], 2), CI_low=round(s['CI'][0], 2),
                                         CI_high=round(s['CI'][1], 2), p_raw=round(s['p_raw'], 4), p_holm=round(s['p_holm'], 4), r_rb=round(s['r_rb'], 3)))
        print(name, X.shape, 'done')
    A = pd.DataFrame(rows); S = pd.DataFrame(stats)
    A.to_csv(f'{a.out}/accuracy.csv', index=False); S.to_csv(f'{a.out}/comparisons.csv', index=False)
    print(A.to_string(index=False)); print(S.to_string(index=False))

if __name__ == '__main__':
    main()
