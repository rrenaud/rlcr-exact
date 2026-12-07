import glob, json, os, torch
from safetensors import safe_open
from transformers import AutoTokenizer
SNAP = glob.glob('/scratch/hf/hub/models--mehuldamani--hotpot-v2-correctness-7b/snapshots/*')[0]
idx = json.load(open(SNAP + '/model.safetensors.index.json'))['weight_map']
with safe_open(os.path.join(SNAP, idx['lm_head.weight']), 'pt') as f: W = f.get_tensor('lm_head.weight').float()
tok = AutoTokenizer.from_pretrained(SNAP)
Wn = torch.nn.functional.normalize(W[:151643], dim=1)
B = '/data/gpuq-runs/rrenaud/rlcr-digit-head-A'
d = torch.load(glob.glob(f'{B}/run-20261206T181914Z-0b99fc9254/checkpoints/*/step1000/digit_head.pt')[0])['delta'].float()
d2 = torch.load(glob.glob(f'{B}/run-20261206T181914Z-67d9c4c73d/checkpoints/*/step800/digit_head.pt')[0])['delta'].float()
dc = d - d.mean(0)
print('per-row cross-seed cos', [round(torch.nn.functional.cosine_similarity(a, b, 0).item(), 2) for a, b in zip(d, d2)])
print('pairwise cos of delta rows (s102@1000):'); C = torch.nn.functional.normalize(d, dim=1); print((C @ C.T).round(decimals=2))
for name, v in [('common-mode mean(delta)', d.mean(0))] + [(f'delta_c[{i}]', dc[i]) for i in range(10)]:
    cs = Wn @ torch.nn.functional.normalize(v, dim=0)
    top = cs.topk(6); bot = (-cs).topk(4)
    print(f'{name:24s} +', [(tok.decode([i]), round(c, 3)) for i, c in zip(top.indices.tolist(), top.values.tolist())],
          ' -', [(tok.decode([i]), round(-c, 3)) for i, c in zip(bot.indices.tolist(), bot.values.tolist())])
