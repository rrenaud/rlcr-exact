"""Linear-probe ceiling: does h at the confidence slots carry more correctness signal than the model's own readout?"""
import json, sys, numpy as np, torch
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
d = sys.argv[1]
H = torch.load(f'{d}/hidden.pt'); A = json.load(open(f'{d}/anatomy.json'))
y = H['y'].numpy().astype(int)
out = {}
for k in ('rlvr', 'nohead', 'head'):
    for slot, name in ((0, 'after_space'), (1, 'decimal')):
        X = H[k][:, slot].float().numpy()
        res = {}
        for C in (0.01, 0.1):
            aucs = []
            for rep in range(5):
                p = np.zeros(len(y))
                for tr, te in StratifiedKFold(5, shuffle=True, random_state=rep).split(X, y):
                    m = make_pipeline(StandardScaler(), PCA(32, random_state=0), LogisticRegression(C=C, max_iter=2000)).fit(X[tr], y[tr])
                    p[te] = m.predict_proba(X[te])[:, 1]
                aucs.append(roc_auc_score(y, p))
            res[C] = (float(np.mean(aucs)), float(np.std(aucs)))
        out[f'{k}/{name}'] = res
        print(k, name, {C: f'{m:.3f}±{s:.3f}' for C, (m, s) in res.items()})
for k, v in A['variants'].items(): print('model own', k, 'auroc', round(v['auroc'], 3), 'brier', round(v['brier'], 4))
json.dump(out, open(f'{d}/probe.json', 'w'))
