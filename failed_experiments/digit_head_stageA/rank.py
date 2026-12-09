import glob, torch, json
B = '/data/gpuq-runs/rrenaud/rlcr-digit-head-A'
out = {}
for seed, run, st in [('s102', 'run-20261206T181914Z-0b99fc9254', 1000), ('s1102', 'run-20261206T181914Z-67d9c4c73d', 1000), ('x0.1', 'run-20261206T181915Z-864ea1444f', 1000)]:
    for s in [50, 200, st]:
        d = torch.load(glob.glob(f'{B}/{run}/checkpoints/*/step{s}/digit_head.pt')[0])['delta'].float()
        U, S, V = torch.linalg.svd(d, full_matrices=False)
        e = (S**2 / (S**2).sum())
        u = U[:, 0] * S[0]; u = u * torch.sign(u[9])
        print(seed, s, 'energy top3', [round(x, 3) for x in e[:3].tolist()], 'u1 (per digit)', [round(x, 4) for x in (-u).tolist()])
        out[f'{seed}_{s}'] = dict(energy=e.tolist(), u1=(-u).tolist(), v1=V[0])
d1 = out['s102_1000']['v1']; d2 = out['s1102_1000']['v1']
print('cross-seed |cos| of top right-singular vector', abs(torch.dot(d1, d2)).item())
print('|cos| v1 step50 vs step1000', abs(torch.dot(out['s102_50']['v1'], d1)).item())
torch.save({k: v['v1'] for k, v in out.items()}, 'scratch_dh/v1.pt')
json.dump({k: dict(energy=v['energy'], u1=v['u1']) for k, v in out.items()}, open('scratch_dh/rank.json', 'w'))
