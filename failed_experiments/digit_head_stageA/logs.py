import glob, json
def recs(d):
    f = glob.glob(d + '/train_*.jsonl')[0]
    R = {}
    for l in open(f):
        r = json.loads(l)
        if r.get('event') == 'train': R[r['step']] = r
    return R
P = '/data/gpuq-runs/rrenaud'
runs = {'head s102': f'{P}/rlcr-digit-head-A/run-20261206T181914Z-0b99fc9254', 'base s102': f'{P}/rlcr-prereg-A/run-20261103T222844Z-9d2314faca',
        'head s1102': f'{P}/rlcr-digit-head-A/run-20261206T181914Z-67d9c4c73d', 'base s1102': f'{P}/rlcr-prereg-A/run-20261110T212237Z-3e9453e9de',
        'head x0.1 s102': f'{P}/rlcr-digit-head-A/run-20261206T181915Z-864ea1444f'}
L = {k: recs(v) for k, v in runs.items()}
for k, R in L.items(): print(k, len(R), min(R), max(R), [x for x in R[max(R)] if x.startswith('fresh')][:3])
out = {}
for k, R in L.items():
    steps = sorted(R)
    out[k] = [dict(step=s, auroc=R[s].get('fresh_auroc'), brier=R[s].get('fresh_expected_brier'), mean=R[s].get('fresh_expected_mean'),
                   mc=R[s].get('fresh_expected_mean_correct'), mw=R[s].get('fresh_expected_mean_wrong'), lp=R[s].get('fresh_level_p'), kl=R[s].get('answer_kl')) for s in steps]
json.dump(out, open('scratch_dh/logs.json', 'w'))
for s in [10, 50, 100, 150, 200, 300, 500, 800]:
    print(s, '  '.join(f"{k}: au {R[s]['fresh_auroc']:.3f} m {R[s]['fresh_expected_mean']:.3f}" for k, R in L.items() if s in R and R[s].get('fresh_auroc') is not None))
