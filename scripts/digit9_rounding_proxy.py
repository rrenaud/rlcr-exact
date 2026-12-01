import gzip, json, sys, numpy as np
from sklearn.metrics import roc_auc_score
L = np.linspace(0, 1, 11)
grids = {"0.1 (rlcr11)": np.linspace(0,1,11), "d/9 (digit9)": np.linspace(0,1,10),
         "0.05 (rlcr21)": np.linspace(0,1,21), "0.2 (6 lv)": np.linspace(0,1,6)}
def rnd(c, g): return g[np.abs(c[:,None]-g[None,:]).argmin(1)]
for path, lo, hi in [(a, int(b), int(c)) for a,b,c in (x.split(':') for x in sys.argv[1:])]:
    E, Y = [], []
    for line in gzip.open(path, 'rt'):
        r = json.loads(line)
        if not (lo <= r['step'] <= hi) or r['tail_fault']: continue
        p = np.array(r['p']); s = p.sum()
        if s <= 0: continue
        E.append((p/s) @ L); Y.append(r['y'])
    E, Y = np.array(E), np.array(Y)
    base = np.mean((E-Y)**2)
    out = [path.split('/')[-1][:40], f"n={len(E)}", f"raw {base:.4f} auc {roc_auc_score(Y,E):.3f}"]
    for k, g in grids.items():
        c = rnd(E, g); out.append(f"{k}: +{np.mean((c-Y)**2)-base:.4f} auc {roc_auc_score(Y,c):.3f}")
    print(" | ".join(out))
