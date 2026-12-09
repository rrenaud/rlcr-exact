"""Weights-only anatomy of the trained digit-row delta (CPU)."""
import glob, json, math, os, torch
from safetensors import safe_open
SNAP = glob.glob('/scratch/hf/hub/models--mehuldamani--hotpot-v2-correctness-7b/snapshots/*')[0]
idx = json.load(open(SNAP + '/model.safetensors.index.json'))['weight_map']
def get(name):
    with safe_open(os.path.join(SNAP, idx[name]), 'pt') as f: return f.get_tensor(name).float()
W = get('lm_head.weight'); ids = list(range(15, 25))
Wd = W[ids]                                   # [10, 3584]
out = {}
out['row_norms'] = Wd.norm(dim=1).tolist()
out['all_row_norm_median'] = W[:151643].norm(dim=1).median().item()
Wc = Wd - Wd.mean(0)                           # differences are what the digit softmax sees
S = torch.linalg.svdvals(Wc); out['centered_svals'] = S.tolist()
cos = torch.nn.functional.normalize(Wd, dim=1); out['cos'] = (cos @ cos.T).tolist()
# deltas
B = '/data/gpuq-runs/rrenaud/rlcr-digit-head-A'
runs = {'s102': 'run-20261206T181914Z-0b99fc9254', 's1102': 'run-20261206T181914Z-67d9c4c73d', 'x0.1': 'run-20261206T181915Z-864ea1444f'}
D = {}
for k, r in runs.items():
    for p in sorted(glob.glob(f'{B}/{r}/checkpoints/*/step*/digit_head.pt'), key=lambda p: int(p.split('step')[-1].split('/')[0])):
        D[(k, int(p.split('step')[-1].split('/')[0]))] = torch.load(p)['delta'].float()
Q, _ = torch.linalg.qr(Wc.T)                   # orthonormal basis of span of centered digit rows (9 used)
Q = Q[:, :9]
rows = []
for (k, s), d in sorted(D.items()):
    cm = d.mean(0); dc = d - cm
    cap = s * (1.6e-5 if k == 'x0.1' else 1.6e-6)                          # Adam's max |coord| after s steps at lr*k
    rows.append(dict(seed=k, step=s, norm=d.norm().item(), common_frac=(cm.norm()**2*10/d.norm()**2).item(),
        diff_norm=dc.norm().item(), rel_to_Wc=(dc.norm()/Wc.norm()).item(),
        in_digit_span=((dc@Q).norm()**2/dc.norm()**2).item(),
        sat_frac=(d.abs() > 0.9*cap).float().mean().item(), mean_abs_over_cap=(d.abs().mean()/cap).item()))
out['deltas'] = rows
def c(a, b): return torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), 0).item()
out['cos_seed_s800'] = c(D[('s102', 1000)], D[('s1102', 1000)])
out['cos_lr'] = c(D[('s102', 1000)] - D[('s102', 1000)].mean(0), D[('x0.1', 1000)] - D[('x0.1', 1000)].mean(0))
out['cos_seed_s800_centered'] = c(D[('s102', 800)] - D[('s102', 800)].mean(0), D[('s1102', 800)] - D[('s1102', 800)].mean(0))
out['cos_step_500_1000'] = c(D[('s102', 500)], D[('s102', 1000)])
out['cos_step_100_1000'] = c(D[('s102', 100)], D[('s102', 1000)])
# increments: is the delta a random walk?  compare consecutive increments
inc = [D[('s102', s2)] - D[('s102', s1)] for s1, s2 in [(100, 200), (200, 300), (300, 400), (400, 500), (500, 600), (600, 700), (700, 800), (800, 900), (900, 1000)]]
out['cos_consecutive_increments'] = [c(a, b) for a, b in zip(inc, inc[1:])]
json.dump(out, open('scratch_dh/weights.json', 'w'), indent=1)
for k, v in out.items():
    if k != 'deltas' and k != 'cos': print(k, [round(x, 4) for x in v] if isinstance(v, list) else round(v, 4))
for r in rows: print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
