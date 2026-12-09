import json, sys
d = sys.argv[1]
W = json.load(open('scratch_dh/weights.json')); RK = json.load(open('scratch_dh/rank.json')); L = json.load(open('scratch_dh/logs.json'))
import os
A = json.load(open(f'{d}/anatomy.json')) if os.path.exists(f'{d}/anatomy.json') else None
P = json.load(open(f'{d}/probe.json')) if os.path.exists(f'{d}/probe.json') else None
def ev(path):
    import glob
    out = {}
    for f in glob.glob(path + '/prereg_eval/dev_step*.json'):
        m = json.load(open(f))
        if 'regen' not in m['tag']: out[int(m['tag'][4:])] = dict(brier=m['brier'], auroc=m['auroc'], acc=m['accuracy'])
    return [dict(step=k, **v) for k, v in sorted(out.items())]
R = '/data/gpuq-runs/rrenaud'
B = dict(
  svals=W['centered_svals'][:9], row_norms=W['row_norms'],
  deltas=W['deltas'], cos_seed=W['cos_seed_s800'], cos_inc=W['cos_consecutive_increments'],
  u1={k: v['u1'] for k, v in RK.items()}, energy={k: v['energy'][:3] for k, v in RK.items()},
  train={k: [dict(step=r['step'], auroc=r['auroc'], mean=r['mean']) for r in v] for k, v in L.items()},
  dev={'head s102': ev(f'{R}/rlcr-digit-head-A/run-20261206T181914Z-0b99fc9254'), 'base s102': ev(f'{R}/rlcr-prereg-A/run-20261103T222844Z-9d2314faca'),
       'head s1102': ev(f'{R}/rlcr-digit-head-A/run-20261206T181914Z-67d9c4c73d'), 'base s1102': ev(f'{R}/rlcr-prereg-A/run-20261110T212237Z-3e9453e9de'),
       'head x0.1 s102': ev(f'{R}/rlcr-digit-head-A/run-20261206T181915Z-864ea1444f')}, cos_lr=W['cos_lr'],
  anat=None if A is None else ({k: v for k, v in A.items() if k not in ('y',)} | {'variants': {k: {kk: vv for kk, vv in v.items() if kk != 'conf'} for k, v in A['variants'].items()}}),
  probe=P)
import torch, glob as G
dd = torch.load(G.glob(f'{R}/rlcr-digit-head-A/run-20261206T181914Z-0b99fc9254/checkpoints/*/step1000/digit_head.pt')[0])['delta'].float()
C = torch.nn.functional.normalize(dd, dim=1); B['delta_cos'] = (C @ C.T).tolist()
json.dump(B, open('scratch_dh/bundle.json', 'w'))
print(len(json.dumps(B)) // 1024, 'KB')
