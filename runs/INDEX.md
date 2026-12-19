# Run index (one line per finished gpuq run; see CLAUDE.md)

| date | experiment | run-id | what | status | dev Brier / AUROC |
|---|---|---|---|---|---|
| 2026-12-06 | rlcr-digit-head-A | run-20261206T180822Z-8030eeaf4f | smoke A2 exact hd0.01 @70ba656 | failed (Adam param-group list shadowed data `groups`; fixed bf82b5c) | — |
| 2026-12-06 | rlcr-digit-head-A | run-20261206T181000Z-e53ff746fd | smoke A2 exact hd0.01 @bf82b5c, 4 steps | ok | step4 0.415 / 0.559 (smoke, not meaningful) |
| 2026-10-14 | rlcr-4090-fit | run-20261014T075429Z-6465f98541 | HF generate throughput + LoRA train-step memory, Qwen2.5 0.5B-7B, RLCR shapes | ok | — |
| 2026-10-14 | rlcr-4090-fit | run-20261014T080955Z-c3b75755ce | vLLM rollout throughput + base-model format/accuracy, Qwen2.5 0.5B-7B, 32x16 rollouts per task | ok | — |
| 2026-10-14 | rlcr-4090-fit | run-20261014T081104Z-e18f3c5c5d | retry: vLLM rollout throughput + base-model format/accuracy (datasets now installed) | cancelled | — |
| 2026-10-14 | rlcr-confvote-k32 | run-20261014T081120Z-1fc8cced49 | smoke: k=32 HF sampling, 3 hotpot + 3 math questions, RLCR 7B ckpts | ok | — |
| 2026-10-14 | rlcr-4090-fit | run-20261014T084135Z-2873c04d99 | retry: vLLM probe 1.5B-7B (0.5B done); hard exit after results, 15 min timeout per model | ok | — |
| 2026-10-14 | rlcr-confvote-k32 | run-20261014T091301Z-1473ae0534 | k=32 vLLM sampling, RLCR 7B: hotpot 1000 + math 500 test questions | ok | — |
| 2026-10-14 | rlcr-4090-fit | run-20261014T091823Z-deec7a50a8 | retry: vLLM probe 3B/7B base + 1.5B/3B/7B Instruct; engine children killed before exit | ok | — |
| 2026-10-14 | rlcr-confvote-k32 | run-20261014T100529Z-097950c619 | k=32 vLLM sampling, RLCR 7B math, 500 test questions (retry: engine-core memory leak between stages) | ok | — |
| 2026-10-15 | rlcr-confvote-grpo | run-20261015T032700Z-6b476004d0 | sanity: LoRA GRPO from RLCR-hotpot, vote_loo only, 32 fixed train questions x32, 6 iters, lr 5e-5 | ok | — |
| 2026-10-15 | rlcr-confvote-grpo | run-20261015T043708Z-01cbc812be | smoke: new per-trajectory logging + top-64 answer/confidence logprobs; 2 iters x 4 questions, eval 8 | ok | — |
| 2026-10-15 | rlcr-confvote-grpo | run-20261015T045940Z-6ed19c096a | arm=control: LoRA GRPO from RLCR-hotpot, RLCR reward only, 15 iters x 16q x 32, held-out eval 300q every 5 + at start | failed | — |
| 2026-10-15 | rlcr-confvote-grpo | run-20261015T045940Z-8c270b4124 | arm=vote: LoRA GRPO from RLCR-hotpot, RLCR reward + 1.5 vote_loo (tau 1), 15 iters x 16q x 32, held-out eval 300q every 5 | cancelled | — |
| 2026-10-15 | rlcr-confvote-grpo | run-20261015T055003Z-6112d1365a | arm=control resume from iter 2 (step 2 OOM fixed: token-budget micro-batches); writes into the original control run dir | ok | — |
| 2026-10-15 | rlcr-confvote-grpo | run-20261015T055003Z-be115e81b8 | arm=vote (restart after OOM fix): RLCR reward + 1.5 vote_loo (tau 1), 15 iters x 16q x 32, held-out eval 300q every 5 | ok | — |
| 2026-10-15 | rlcr-confvote-grpo | run-20261015T055003Z-24a4c2048a | fixed-sample confidence eval: base vs control@14 vs vote@14 on base held-out samples (300q x32) | ok | — |
| 2026-10-15 | rlcr-math-cache | run-20261015T210403Z-e106aa7212 | RLCR-math 7B rollouts: official test + fresh dev greedy, 2000 fresh train x8 at T=0.7 | cancelled | — |
| 2026-10-15 | rlcr-math-cache | run-20261015T212410Z-d16f220bfe | RLCR-math 7B rollouts with conf-vote logging (token ids, sampled logprobs, top-64 on answer/confidence): test+dev greedy, 2000 train x8 | ok | — |
| 2026-10-15 | rlcr-judge | run-20261015T212616Z-ef4ea4157d | Qwen judge validation: score C/G/P/N/H/AA pairs, question-only and with context | ok | — |
| 2026-10-15 | rlcr-judge | run-20261015T212950Z-2c7cd10805 | Judge: rollout byte-identity smoke + Qwen sidecars for k32 baseline and arm evals (q, ctx) | ok | — |
| 2026-10-15 | rlcr-confvote-grpo | run-20261015T213000Z-74de255511 | check rollout_vllm 0a690f0 vs old and vs exact-conf math cache | ok | — |
| 2026-10-15 | rlcr-judge | run-20261015T224458Z-474d6c1454 | Judge validation with Qwen2.5-7B-Instruct as alternative judge (same pairs, q and ctx) | ok | — |
| 2026-10-15 | rlcr-judge | run-20261015T224523Z-1b4c727aed | Retry: rollout byte-identity smoke + Qwen sidecars (release GPU between vLLM runs) | ok | — |
| 2026-10-15 | rlcr-confvote-grpo | run-20261015T224646Z-44b2ab4027 | rollout_vllm.py regression check (retry: release leaked engine after old version) | ok | — |
| 2026-10-15 | rlcr-judge | run-20261015T225144Z-c62737a0cd | vLLM determinism check + Qwen2.5-7B-Instruct judge sidecars for k32 baseline and arm evals | ok | — |
| 2026-10-15 | rlcr-math-frozen | run-20261015T230740Z-ce6e92f8f6 | smoke: trie vs digit confidence scorers on untrained RLCR-math (agreement, speed, memory) + 3-step train per scorer x objective | ok | — |
| 2026-10-15 | rlcr-math-frozen | run-20261015T232242Z-93f3c9dc36 | Stage A sweep: digit scorer, exact, lr 3e-4, seed 0, 500 steps (first run; measures step time) | cancelled | — |
| 2026-10-16 | rlcr-math-frozen | run-20261015T232731Z-fd144d67c7 | Stage A sweep: digit, exact, lr 3e-4, seed 0, 500 steps (rerun: backward stops at layer 14) | cancelled | — |
| 2026-10-16 | rlcr-hotpot-cache | run-20261016T003439Z-bc13159a85 | RLCR-hotpot 7B rollouts (shared rollout_vllm.py logging): paper test 500 + fresh dev 1000 greedy, fresh train 2000 x8 T=0.7 | ok | — |
| 2026-10-16 | rlcr-hotpot-frozen | run-20261016T011428Z-e9054eafab | HotpotQA: top-64 reference cache of the training rows, hotpot scorer vs vLLM greedy on test, 3-step train per objective | ok | — |
| 2026-10-16 | rlcr-math-frozen | run-20261016T021907Z-c918d9854a | Stage A sweep: hotpot, exact, lr 3e-4, seed 0, 500 steps  --ref-topk /data/gpuq-runs/rrenaud/rlcr-hotpot-frozen/run-20261016T011428Z-e9054eafab/ref_topk_train | cancelled | — |
| 2026-10-16 | rlcr-hotpot-frozen | run-20261016T031122Z-6c52ffb8a7 | Packed shared-prefix scoring vs per-row on RLCR-hotpot (bf16 values, greedy, grads, time) + 20-step timing | ok | — |
| 2026-10-16 | rlcr-hotpot-frozen | run-20261016T034417Z-a2eac8d77a | Packed vs per-row scoring on Qwen2.5-0.5B, fp32 and bf16, real HotpotQA groups (bug vs bf16 noise) | ok | — |
| 2026-10-16 | rlcr-hotpot-frozen | run-20261016T034819Z-bcc2887181 | Stage A sweep: hotpot, exact, lr 3e-4, seed 0, 500 steps  --ref-topk /data/gpuq-runs/rrenaud/rlcr-hotpot-frozen/run-20261016T011428Z-e9054eafab/ref_topk_train | ok | — |
| 2026-10-16 | rlcr-hotpot-frozen | run-20261016T051422Z-192ccfed76 | Stage A sweep: hotpot, sampled, lr 3e-4, seed 0, 500 steps  --ref-topk /data/gpuq-runs/rrenaud/rlcr-hotpot-frozen/run-20261016T011428Z-e9054eafab/ref_topk_train | ok | — |
| 2026-10-16 | rlcr-hotpot-uncal | run-20261016T060211Z-a928ef6ca0 | format/calibration probe: Qwen2.5-7B base and RLVR-hotpot under tabc_long | ok | — |
| 2026-10-16 | rlcr-hotpot-frozen | run-20261016T073128Z-630713f7f4 | Stage A sweep: hotpot, exact, lr 1e-4, seed 0, 500 steps  --ref-topk /data/gpuq-runs/rrenaud/rlcr-hotpot-frozen/run-20261016T011428Z-e9054eafab/ref_topk_train | ok | — |
| 2026-10-16 | rlcr-hotpot-rlvr-cache | run-20261016T073943Z-04bf759137 | RLVR-hotpot rollouts under tabc_long: fresh test/dev greedy, train 2000x8 T=0.7 | ok | — |
| 2026-10-16 | rlcr-hotpot-frozen | run-20261016T090431Z-ea432f35a9 | Stage A sweep: hotpot, sampled, lr 1e-4, seed 0, 500 steps  --ref-topk /data/gpuq-runs/rrenaud/rlcr-hotpot-frozen/run-20261016T011428Z-e9054eafab/ref_topk_train | ok | — |
| 2026-10-16 | rlcr-hotpot-frozen | run-20261016T112537Z-72f894b85c | Stage A sweep: hotpot, exact, lr 1e-3, seed 0, 500 steps  --ref-topk /data/gpuq-runs/rrenaud/rlcr-hotpot-frozen/run-20261016T011428Z-e9054eafab/ref_topk_train | ok | — |
| 2026-10-16 | rlcr-hotpot-frozen | run-20261016T125140Z-9418f77144 | Stage A sweep: hotpot, sampled, lr 1e-3, seed 0, 500 steps  --ref-topk /data/gpuq-runs/rrenaud/rlcr-hotpot-frozen/run-20261016T011428Z-e9054eafab/ref_topk_train | ok | — |
| 2026-10-16 | rlcr-hotpot-rlvr-frozen | run-20261016T144115Z-73d8ea5b8b | RLVR start: ref top-64 cache, scorer check on dev, 3-step smoke per objective | ok | — |
| 2026-10-16 | rlcr-hotpot-rlvr-frozen | run-20261016T152545Z-a68cc2e613 | Stage A sweep: hotpot-rlvr, exact, lr 3e-4, seed 0, 500 steps  --ref-topk /data/gpuq-runs/rrenaud/rlcr-hotpot-rlvr-frozen/run-20261016T144115Z-73d8ea5b8b/ref_topk_train | ok | — |
| 2026-10-16 | rlcr-hotpot-rlvr-frozen | run-20261016T163047Z-9e97918858 | Stage A sweep: hotpot-rlvr, sampled, lr 3e-4, seed 0, 500 steps  --ref-topk /data/gpuq-runs/rrenaud/rlcr-hotpot-rlvr-frozen/run-20261016T144115Z-73d8ea5b8b/ref_topk_train | cancelled | — |
| 2026-10-16 | rlcr-hotpot-rlvr-frozen | run-20261016T165831Z-edf3586127 | overfit check: 1 or 4 problems, 200 steps, W 0/1, exact and sampled | ok | — |
| 2026-10-16 | rlcr-hotpot-rlvr-frozen | run-20261016T183843Z-406f8578ab | overfit check, 4 problems, lr 1e-5/3e-5/1e-4 exact + 3e-5 sampled, W=1 | cancelled | — |
| 2026-10-16 | rlcr-hotpot-rlvr-frozen | run-20261016T190650Z-de699b78e8 | Stage A sweep: hotpot-rlvr, exact, lr 3e-4, seed 0, 500 steps --support-floor 0.03 --ref-topk /data/gpuq-runs/rrenaud/rlcr-hotpot-rlvr-frozen/run-20261016T144115Z-73d8ea5b8b/ref_topk_train | ok | — |
| 2026-10-16 | rlcr-hotpot-rlvr-frozen | run-20261016T201153Z-b3916c0c0d | Stage A sweep: hotpot-rlvr, exact, lr 3e-4, seed 0, 500 steps --support-floor 0.01 --ref-topk /data/gpuq-runs/rrenaud/rlcr-hotpot-rlvr-frozen/run-20261016T144115Z-73d8ea5b8b/ref_topk_train | cancelled | — |
| 2026-10-16 | rlcr-hotpot-rlvr-frozen | run-20261016T201646Z-b68f9bddcb | gradient check: J vs answer-KL vs floor, consistency across 24 full-data batches | ok | — |
| 2026-10-16 | rlcr-hotpot-rlvr-frozen | run-20261016T202322Z-3cac354d9b | gradient check: start vs trained adapters, with calibration-only term | ok | — |
| 2026-10-16 | rlcr-hotpot-rlvr-frozen | run-20261016T210934Z-900f6deb93 | smoke: per-term gradient decomposition logging | ok | — |
| 2026-10-16 | rlcr-hotpot-rlvr-frozen | run-20261016T211500Z-16781e09fa | Stage A sweep: hotpot-rlvr, exact, lr 3e-4, seed 0, 500 steps --answer-kl 0.1 --ref-topk /data/gpuq-runs/rrenaud/rlcr-hotpot-rlvr-frozen/run-20261016T144115Z-73d8ea5b8b/ref_topk_train --support-floor 0.03 | ok | — |
| 2026-10-16 | rlcr-hotpot-rlvr-frozen | run-20261016T222208Z-cb89e2b8ce | Stage A sweep: hotpot-rlvr, exact, lr 3e-4, seed 0, 500 steps --answer-kl 0.03 --ref-topk /data/gpuq-runs/rrenaud/rlcr-hotpot-rlvr-frozen/run-20261016T144115Z-73d8ea5b8b/ref_topk_train --support-floor 0.03 --grad-decomp-every 25 | ok | — |
| 2026-10-17 | rlcr-hotpot-rlvr-frozen | run-20261016T232911Z-75ade87874 | Stage A sweep: hotpot-rlvr, exact, lr 3e-4, seed 0, 500 steps --answer-kl 0.01 --ref-topk /data/gpuq-runs/rrenaud/rlcr-hotpot-rlvr-frozen/run-20261016T144115Z-73d8ea5b8b/ref_topk_train --support-floor 0.03 --grad-decomp-every 25 | ok | — |
| 2026-10-17 | rlcr-hotpot-rlvr-frozen | run-20261017T003639Z-9143c6c52d | Stage A sweep: hotpot-rlvr, sampled, lr 3e-4, seed 0, 500 steps --answer-kl 0.01 --ref-topk /data/gpuq-runs/rrenaud/rlcr-hotpot-rlvr-frozen/run-20261016T144115Z-73d8ea5b8b/ref_topk_train --support-floor 0.03 --grad-decomp-every 25 | ok | — |
| 2026-10-17 | rlcr-hotpot-rlvr-geneval | run-20261017T011050Z-2641c372bc | Generation check: LoRA-on greedy dev+test accuracy vs base, W 0.01/0.03/0.1 runs + base regen control | ok | — |
| 2026-10-17 | rlcr-hotpot-rlvr-geneval | run-20261017T012315Z-6119f96e69 | Generation check: sampled W 0.01 F 0.03 run | ok | — |
| 2026-10-17 | rlcr-hotpot-rlvr-frozen | run-20261017T024226Z-6f60d176d3 | Stage A sweep: hotpot-rlvr, exact, lr 0.00044, seed 0, 500 steps --answer-kl 0.0045 --support-floor 0.028 --ref-topk /data/gpuq-runs/rrenaud/rlcr-hotpot-rlvr-frozen/run-20261016T144115Z-73d8ea5b8b/ref_topk_train --grad-decomp-every 25 | ok | — |
| 2026-10-17 | rlcr-hotpot-rlvr-frozen | run-20261017T035829Z-b7acda8d85 | Stage A sweep: hotpot-rlvr, sampled, lr 0.0014, seed 0, 500 steps --answer-kl 0.011 --support-floor 0.041 --ref-topk /data/gpuq-runs/rrenaud/rlcr-hotpot-rlvr-frozen/run-20261016T144115Z-73d8ea5b8b/ref_topk_train --grad-decomp-every 25 | ok | — |
| 2026-10-17 | rlcr-hotpot-rlvr-frozen | run-20261017T053033Z-f7a8d5b69e | Stage A sweep: hotpot-rlvr, exact, lr 0.00027, seed 0, 500 steps --answer-kl 0.011 --support-floor 0.0077 --ref-topk /data/gpuq-runs/rrenaud/rlcr-hotpot-rlvr-frozen/run-20261016T144115Z-73d8ea5b8b/ref_topk_train --grad-decomp-every 25 | ok | — |
| 2026-10-17 | rlcr-hotpot-rlvr-frozen | run-20261017T064836Z-060adeaf20 | Stage A sweep: hotpot-rlvr, sampled, lr 0.00044, seed 0, 500 steps --answer-kl 0.0016 --support-floor 0.022 --ref-topk /data/gpuq-runs/rrenaud/rlcr-hotpot-rlvr-frozen/run-20261016T144115Z-73d8ea5b8b/ref_topk_train --grad-decomp-every 25 | ok | — |
| 2026-10-17 | rlcr-hotpot-rlvr-frozen | run-20261017T082158Z-eaa23b9a94 | Stage A sweep: hotpot-rlvr, exact, lr 0.00037, seed 0, 500 steps --answer-kl 0.035 --support-floor 0.024 --warmup-steps 17 --decay-frac 0.23 --ref-topk /data/gpuq-runs/rrenaud/rlcr-hotpot-rlvr-frozen/run-20261016T144115Z-73d8ea5b8b/ref_topk_train --grad-decomp-every 25 | ok | — |
| 2026-10-17 | rlcr-hotpot-rlvr-frozen | run-20261017T093701Z-38e0ccd686 | Stage A sweep: hotpot-rlvr, sampled, lr 8.5e-05, seed 0, 500 steps --answer-kl 0.047 --support-floor 0.031 --ref-topk /data/gpuq-runs/rrenaud/rlcr-hotpot-rlvr-frozen/run-20261016T144115Z-73d8ea5b8b/ref_topk_train --grad-decomp-every 25 | ok | — |
| 2026-10-17 | rlcr-hotpot-rlvr-frozen | run-20261017T110904Z-38db1ab213 | Stage A sweep: hotpot-rlvr, exact, lr 0.00037, seed 0, 500 steps --answer-kl 0.02 --support-floor 0.053 --ref-topk /data/gpuq-runs/rrenaud/rlcr-hotpot-rlvr-frozen/run-20261016T144115Z-73d8ea5b8b/ref_topk_train --grad-decomp-every 25 | ok | — |
| 2026-10-17 | rlcr-hotpot-rlvr-frozen | run-20261017T122508Z-d82d6ff5d5 | Stage A sweep: hotpot-rlvr, sampled, lr 0.00045, seed 0, 500 steps --answer-kl 0.022 --support-floor 0.018 --warmup-steps 28 --decay-frac 0.13 --ref-topk /data/gpuq-runs/rrenaud/rlcr-hotpot-rlvr-frozen/run-20261016T144115Z-73d8ea5b8b/ref_topk_train --grad-decomp-every 25 | ok | — |
| 2026-10-17 | rlcr-hotpot-rlvr-frozen | run-20261017T135711Z-92097925a7 | Stage A sweep: hotpot-rlvr, exact, lr 0.00013, seed 0, 500 steps --answer-kl 0.031 --support-floor 0.024 --ref-topk /data/gpuq-runs/rrenaud/rlcr-hotpot-rlvr-frozen/run-20261016T144115Z-73d8ea5b8b/ref_topk_train --grad-decomp-every 25 | ok | — |
| 2026-10-17 | rlcr-hotpot-rlvr-frozen | run-20261017T151214Z-5a6edf273c | Stage A sweep: hotpot-rlvr, sampled, lr 0.00015, seed 0, 500 steps --answer-kl 0.12 --support-floor 0.082 --ref-topk /data/gpuq-runs/rrenaud/rlcr-hotpot-rlvr-frozen/run-20261016T144115Z-73d8ea5b8b/ref_topk_train --grad-decomp-every 25 | ok | — |
| 2026-10-17 | rlcr-hotpot-rlvr-frozen | run-20261017T164344Z-0c66867cef | Stage A sweep: hotpot-rlvr, sampled, lr 0.00049, seed 0, 500 steps --answer-kl 0.021 --support-floor 0.046 --ref-topk /data/gpuq-runs/rrenaud/rlcr-hotpot-rlvr-frozen/run-20261016T144115Z-73d8ea5b8b/ref_topk_train --grad-decomp-every 25 | ok | — |
| 2026-10-17 | rlcr-hotpot-rlvr-frozen | run-20261017T181447Z-e3a3659e79 | Stage A sweep: hotpot-rlvr, exact, lr 0.00037, seed 1, 500 steps --answer-kl 0.02 --support-floor 0.053 --ref-topk /data/gpuq-runs/rrenaud/rlcr-hotpot-rlvr-frozen/run-20261016T144115Z-73d8ea5b8b/ref_topk_train --grad-decomp-every 25 | ok | — |
| 2026-10-17 | rlcr-hotpot-rlvr-frozen | run-20261017T191921Z-bdd5601fab | Floor-off continuation: best exact adapter + 200 steps, F 0 | cancelled | — |
| 2026-10-17 | rlcr-hotpot-rlvr-frozen | run-20261017T192950Z-896d471f5a | Stage A sweep: hotpot-rlvr, sampled, lr 0.00028, seed 0, 500 steps --answer-kl 0.018 --support-floor 0.14 --ref-topk /data/gpuq-runs/rrenaud/rlcr-hotpot-rlvr-frozen/run-20261016T144115Z-73d8ea5b8b/ref_topk_train --grad-decomp-every 25 | failed | — |
| 2026-10-17 | rlcr-hotpot-rlvr-frozen | run-20261017T194040Z-9d28d609aa | Smoke: hotpot-stop scorer (end token scored, tail-fault rows kept): vLLM agreement, mass, 10 steps each objective | ok | — |
| 2026-10-17 | rlcr-hotpot-rlvr-frozen | run-20261017T205519Z-72813b497d | Check: packed bf16 numerics vs trie size/placement (decides packed KL reference) | ok | — |
| 2026-10-17 | rlcr-hotpot-rlvr-frozen | run-20261017T205754Z-5cced962dd | Stage A sweep: hotpot-rlvr, exact, lr 0.00037, seed 2, 500 steps --answer-kl 0.02 --support-floor 0.053 --ref-topk /data/gpuq-runs/rrenaud/rlcr-hotpot-rlvr-frozen/run-20261016T144115Z-73d8ea5b8b/ref_topk_train --grad-decomp-every 25 | ok | — |
| 2026-10-18 | rlcr-hotpot-rlvr-frozen | run-20261018T021027Z-b9f02baa42 | stop_by_value: does p(</confidence> eos / v) vary with v | ok | — |
| 2026-10-18 | rlcr-hotpot-rlvr-frozen | run-20261018T050417Z-d986989153 | smoke: rlcr11 scorer (11 levels through eos), check + 10 steps each objective | ok | — |
| 2026-10-18 | rlcr-hotpot-rlvr-frozen | run-20261018T050522Z-eeac77918e | ref cache: untrained RLVR-hotpot top-64 for tail-ok training rows (hotpot-stop / rlcr11) | ok | — |
| 2026-10-18 | rlcr-hotpot-rlvr-frozen | run-20261018T054143Z-2f428b8df7 | rlcr11 exact, leader config lr 3.7e-4 W 0.02 F 0.053, 500 steps, tail-ok ref, gen check | ok | — |
| 2026-10-18 | rlcr-hotpot-rlvr-frozen | run-20261018T054143Z-a6856dbb0b | rlcr11 sampled, leader config lr 3.7e-4 W 0.02 F 0.053, 500 steps, tail-ok ref, gen check | cancelled | — |
| 2026-10-18 | rlcr-hotpot-rlvr-frozen | run-20261018T075848Z-897acdab27 | rlcr11 sampled, lr 2.8e-4 W 0.018 F 0.14 (best sampled config was F 0.14), 500 steps, gen check | ok | — |
| 2026-10-18 | rlcr-hotpot-rlvr-frozen | run-20261018T082214Z-5360c9f4d7 | check: sampled one-pass draws == old two-pass (--sampled-prepass), 20 steps k=4, step time | ok | — |
| 2026-10-18 | rlcr-hotpot-rlvr-frozen | run-20261018T082214Z-299812d4d8 | rlcr11 sampled, lr 2.8e-4 W 0.018 F 0.3, 500 steps, gen check | ok | — |
| 2026-10-18 | rlcr-hotpot-rlvr-frozen | run-20261018T094029Z-0eb0229bf4 | check: sampled q no-grad vs training forward, draws, backward determinism (why one-pass != two-pass) | ok | — |
| 2026-10-18 | rlcr-hotpot-rlvr-frozen | run-20261018T094029Z-3a04dcf2fc | rlcr11 sampled k=4 draws/row, exact-leader config lr 3.7e-4 W 0.02 F 0.053 (dose-response k=1..exact), 500 steps, gen check | ok | — |
| 2026-10-18 | rlcr-hotpot-rlvr-frozen | run-20261018T094029Z-7097d5f3e4 | rlcr11 sampled k=16 draws/row, exact-leader config lr 3.7e-4 W 0.02 F 0.053 (dose-response k=1..exact), 500 steps, gen check | ok | — |
| 2026-10-18 | rlcr-hotpot-rlvr-frozen | run-20261018T094029Z-3eaba58fb0 | rlcr11 sampled k=64 draws/row, exact-leader config lr 3.7e-4 W 0.02 F 0.053 (dose-response k=1..exact), 500 steps, gen check | ok | — |
| 2026-10-18 | rlcr-hotpot-rlvr-frozen | run-20261018T172542Z-553cf0778a | k-sweep: sampled k=1, rlcr11 leader lr 3.7e-4 W 0.02 F 0.053, seed 0 | ok | — |
| 2026-10-18 | rlcr-hotpot-rlvr-frozen | run-20261018T172542Z-ca56aaf579 | k-sweep: sampled k=2, rlcr11 leader lr 3.7e-4 W 0.02 F 0.053, seed 0 | ok | — |
| 2026-10-18 | rlcr-hotpot-rlvr-frozen | run-20261018T172542Z-88460c8051 | k-sweep: exact, rlcr11 leader lr 3.7e-4 W 0.02 F 0.053, seed 1 | ok | — |
| 2026-10-18 | rlcr-hotpot-rlvr-frozen | run-20261018T172543Z-70a9c85d80 | k-sweep: sampled k=4, rlcr11 leader lr 3.7e-4 W 0.02 F 0.053, seed 1 | ok | — |
| 2026-10-18 | rlcr-hotpot-rlvr-frozen | run-20261018T172543Z-d74737db0f | k-sweep: sampled k=1, rlcr11 leader lr 3.7e-4 W 0.02 F 0.053, seed 1 | ok | — |
| 2026-10-19 | rlcr-math-uncal | run-20261019T050640Z-af3dc5c20a | probe: RLVR-math and Qwen2.5-7B base under tabc, 300 dev greedy + 100x8 train, tag entropy / copying / headroom | ok | — |
| 2026-10-19 | rlcr-math-uncal | run-20261019T072732Z-636fd3e715 | prompt probe: RLVR-math analysis-only regeneration under 9 prompts (300 dev greedy + 100x4 train T0.7), trie scoring + tag hidden states | ok | — |
| 2026-10-19 | rlcr-math-rlvr-cache | run-20261019T072732Z-a698e7495d | RLVR-math think+answer prefixes (stop at </answer>) under tabc: test/dev 1000 greedy, train 2000x8 T0.7 | ok | — |
| 2026-10-19 | rlcr-math-uncal | run-20261019T080940Z-0d3c2d6482 | rescore math prompt probe (636fd3e715) with candidates covering both closings | ok | — |
| 2026-10-19 | rlcr-hotpot-rlvr-frozen | run-20261019T080940Z-9ce6155257 | k-sweep: sampled k=1 lr check, rlcr11 W 0.02 F 0.053, lr 0.00015 seed 0 | ok | — |
| 2026-10-19 | rlcr-math-uncal | run-20261019T091622Z-ee92567dfc | rescore math prompt probe 636fd3e715 with both closings (retry: closing-token id fix) | ok | — |
| 2026-10-19 | rlcr-math-pilot | run-20261019T091622Z-9b30d6da85 | math pilot prep: regenerate RLVR-math cache analysis under rederive and control (test/dev greedy, train 2000x8 T0.7) + top-64 reference | cancelled | — |
| 2026-10-19 | rlcr-math-pilot | run-20261019T104921Z-8611e96354 | math pilot prep: regenerate RLVR-math cache analysis under verify_open and rederive (test/dev greedy, train 2000x8 T0.7) + top-64 reference | ok | — |
| 2026-10-19 | rlcr-math-pilot | run-20261019T112012Z-62c2be1175 | math pilot verify_open: exact, rlcr11-math, lr 3.7e-4 W 0.02 F 0.053, seed 0 | failed | — |
| 2026-10-19 | rlcr-math-pilot | run-20261019T112012Z-ed5d5d2b39 | math pilot verify_open: sampled k=1, rlcr11-math, lr 3.7e-4 W 0.02 F 0.053, seed 0 | cancelled | — |
| 2026-10-19 | rlcr-math-pilot | run-20261019T142426Z-e678e8eb65 | math pilot verify_open: exact, rlcr11-math, lr 3.7e-4 W 0.02 F 0.053, seed 0, micro-batch 2 (retry after OOM) | ok | — |
| 2026-10-19 | rlcr-math-pilot | run-20261019T164450Z-748a7e8142 | math generation check: verify_open exact pilot e678e8eb65 adapter + verify_open base rollouts (shared gen_base) | ok | — |
| 2026-10-19 | rlcr-math-pilot | run-20261019T164456Z-cfb04ef0fa | math pilot verify_open: sampled k=1, rlcr11-math, lr 3.7e-4 W 0.02 F 0.053, seed 0, micro-batch 2 (retry after OOM) | ok | — |
| 2026-10-20 | rlcr-math-pilot | run-20261019T164456Z-0add2ee55f | math pilot rederive: exact, rlcr11-math, lr 3.7e-4 W 0.02 F 0.053, seed 0, micro-batch 2 (retry after OOM) | ok | — |
| 2026-10-20 | rlcr-math-pilot | run-20261019T164456Z-c36c467034 | math pilot rederive: sampled k=1, rlcr11-math, lr 3.7e-4 W 0.02 F 0.053, seed 0, micro-batch 2 (retry after OOM) | ok | — |
| 2026-10-20 | rlcr-math-pilot | run-20261019T174718Z-3a4f9ef4fb | math generation check noise floor: verify_open base regenerated (no adapter) vs gen_base | ok | — |
| 2026-10-20 | rlcr-hotpot-rlvr-frozen | run-20261019T233718Z-f80ebd540a | k-sweep: sampled k=1 lr check, rlcr11 W 0.02 F 0.053, lr 0.00025 seed 0 | ok | — |
| 2026-10-20 | rlcr-hotpot-rlvr-frozen | run-20261019T233718Z-c6ad1fab82 | k-sweep: exact seed 2, rlcr11 W 0.02 F 0.053, lr 0.00037 seed 2 | ok | — |
| 2026-10-20 | rlcr-hotpot-rlvr-frozen | run-20261019T233718Z-614403a31e | k-sweep: sampled k=1 seed 2, rlcr11 W 0.02 F 0.053, lr 0.00037 seed 2 | ok | — |
| 2026-10-20 | rlcr-hotpot-rlvr-cache | run-20261019T233718Z-4511bf5189 | more data: RLVR-hotpot rollouts for the 2000 unused fresh-train questions (8 each, T0.7), combined 4k train file + top-64 reference | ok | — |
| 2026-10-20 | rlcr-hotpot-rlvr-frozen | run-20261019T233718Z-f6f79693af | more data: exact on 4k train questions, 1000 steps (one pass), rlcr11 leader lr 3.7e-4 W 0.02 F 0.053, seed 0 | ok | — |
| 2026-10-20 | rlcr-hotpot-rlvr-frozen | run-20261019T233718Z-14e17b274c | more data: sampled k=1 on 4k train questions, 1000 steps (one pass), rlcr11 leader lr 3.7e-4 W 0.02 F 0.053, seed 0 | ok | — |
| 2026-10-20 | rlcr-hotpot-rlvr-frozen | run-20261019T233719Z-c52ba3bbb2 | lr x k: exact at lr 6e-4, rlcr11 W 0.02 F 0.053, seed 0 | ok | — |
| 2026-10-20 | rlcr-hotpot-rlvr-frozen | run-20261019T233719Z-a5f1f84eb9 | lr x k: sampled --samples-per-row 16 at lr 6e-4, rlcr11 W 0.02 F 0.053, seed 0 | ok | — |
| 2026-10-20 | rlcr-hotpot-rlvr-frozen | run-20261020T190356Z-7160784511 | floor ablation: exact 2k, constant F 0.053 (rerun with floor diagnostics), seed 0 | cancelled | — |
| 2026-10-20 | rlcr-hotpot-rlvr-frozen | run-20261020T191159Z-95a255fdba | floor ablation: exact 2k, F 0.053 annealed to 0 from step 300 (--floor-decay-from 0.6), seed 0, checkpoints every 100 | ok | — |
| 2026-10-20 | rlcr-hotpot-rlvr-frozen | run-20261020T191404Z-53015021a2 | floor-off continuation: exact 4k step-1000 adapter + Adam state, 500 more steps (second pass) with F 0 | ok | — |
| 2026-10-20 | rlcr-hotpot-rlvr-frozen | run-20261020T191404Z-e297879bd0 | floor-off continuation control: exact 4k step-1000 adapter + Adam state, 500 more steps (second pass) with F 0.053 | ok | — |
| 2026-10-21 | rlcr-hotpot-rlvr-frozen | run-20261020T191407Z-8d3a33807b | floor ablation: exact 2k, no floor (F 0), seed 0, checkpoints every 100 | ok | — |
| 2026-10-21 | rlcr-shared-vllm | run-20261020T235936Z-d4a0e923f9 | prototype: vLLM in-process weights shared with a PEFT LoRA trainer (bind, logits match, adapter update visible to vLLM, cycle timing) | failed | — |
| 2026-10-21 | rlcr-shared-vllm | run-20261021T000556Z-229abfca19 | prototype retry: bind plain tensors (vLLM Parameter subclass) | failed | — |
| 2026-10-21 | rlcr-shared-vllm | run-20261021T000645Z-ad0c729f41 | prototype retry 2: device check fix | failed | — |
| 2026-10-21 | rlcr-shared-vllm | run-20261021T000744Z-ceaf8dbc95 | prototype retry 3: cycle timing with logits_to_keep, micro-batch 2 | ok | — |
| 2026-10-21 | rlcr-shared-vllm | run-20261021T010326Z-3f636acb45 | parity: train_frozen --backend vllm (shared weights), hotpot leader exact seed 0, 200 steps, vs the HF-backend seed-0 run | ok | — |
| 2026-10-21 | rlcr-shared-vllm | run-20261021T011221Z-62778bc0e2 | refresh smoke: --refresh-every 50 (fresh rollouts from the current adapter, online top-64 reference), hotpot leader exact seed 0, 100 steps | ok | — |
| 2026-10-21 | rlcr-shared-vllm | run-20261021T015957Z-deae582b7d | step 4: --refresh-every 1, hotpot leader exact seed 0, 200 steps (vs N=inf parity run 3f636acb45) | ok | — |
| 2026-10-21 | rlcr-shared-vllm | run-20261021T020143Z-aef7b2b453 | B1: overfit 8 questions, on-policy (--refresh-every 1), --answer-pg 1 --pg-reward accuracy, 60 steps | ok | — |
| 2026-10-21 | rlcr-shared-vllm | run-20261021T020143Z-d1ac4d2dbb | B1: overfit 8 questions, on-policy (--refresh-every 1), --answer-pg 0 --pg-reward accuracy, 60 steps | ok | — |
| 2026-10-21 | rlcr-shared-vllm | run-20261021T020153Z-0d23bce941 | step 4: --refresh-every 50, hotpot leader exact seed 0, 200 steps (vs N=inf parity run 3f636acb45) | ok | — |
| 2026-10-21 | rlcr-shared-vllm | run-20261021T050827Z-be6a496581 | B1b: answer PG alone (--conf-weight 0, no floor), alpha 1, 8 band-0.3-0.7 questions, 60 steps, grad decomp | ok | — |
| 2026-10-21 | rlcr-shared-vllm | run-20261021T050827Z-bf1ad4aaeb | B1b control: --conf-weight 0, alpha 0 (KL only), same questions | ok | — |
| 2026-10-21 | rlcr-shared-vllm | run-20261021T050827Z-987210896a | B1c: conf on + floor 0.053, alpha 1, band questions, grad decomp (is PG swamped?) | ok | — |
| 2026-10-21 | rlcr-shared-vllm | run-20261021T071349Z-a8553a8fd1 | B1b alpha 10: answer PG alone (conf off), band questions | ok | — |
| 2026-10-21 | rlcr-shared-vllm | run-20261021T071350Z-d1bd156795 | B1b alpha -10: sign check (accuracy should fall) | ok | — |
| 2026-10-21 | rlcr-shared-vllm | run-20261021T071350Z-ed0b78c2ea | B1b alpha 3: dose-response | ok | — |
| 2026-10-21 | rlcr-shared-vllm | run-20261021T071350Z-57a74678e0 | B1c alpha 10: conf on + floor, band questions | ok | — |
| 2026-10-21 | rlcr-shared-vllm | run-20261021T071350Z-b704df174c | B3 preview: exact Stage B alpha 10, full data N=1, 200 steps (vs deae582b7d) | ok | — |
| 2026-10-21 | rlcr-shared-vllm | run-20261021T071350Z-b4819c1f2d | step 4 N=1 seed 1, 200 steps (on-policy Stage A seed noise) | ok | — |
| 2026-10-21 | rlcr-shared-vllm | run-20261021T071350Z-f3f42b3980 | Stage A on-policy N=1 seed 0, 500 steps (baseline for B3 length) | ok | — |
| 2026-10-21 | rlcr-shared-vllm | run-20261021T184707Z-520c2a8d01 | smoke: --gen-dev-every 10 (dev-limit 100), progressive calibration, adv split; from 2k leader, extra-2k questions, alpha 10, 20 steps | ok | — |
| 2026-10-21 | rlcr-shared-vllm | run-20261021T184707Z-1fae00e197 | B2 seed 0 alpha 0: from Stage A 2k leader, on-policy on the 2k unseen questions, 300 steps, gen dev every 100 | ok | — |
| 2026-10-21 | rlcr-shared-vllm | run-20261021T184707Z-03a4004c91 | B2 seed 0 alpha 3: from Stage A 2k leader, on-policy on the 2k unseen questions, 300 steps, gen dev every 100 | ok | — |
| 2026-10-21 | rlcr-shared-vllm | run-20261021T184707Z-d20d121b9b | B2 seed 0 alpha 10: from Stage A 2k leader, on-policy on the 2k unseen questions, 300 steps, gen dev every 100 | ok | — |
| 2026-10-22 | rlcr-shared-vllm | run-20261021T184707Z-35a7187bfc | B2 seed 1 alpha 0: from Stage A 2k leader, on-policy on the 2k unseen questions, 300 steps, gen dev every 100 | ok | — |
| 2026-10-22 | rlcr-shared-vllm | run-20261021T184707Z-950f198c80 | B2 seed 1 alpha 3: from Stage A 2k leader, on-policy on the 2k unseen questions, 300 steps, gen dev every 100 | cancelled | — |
| 2026-10-22 | rlcr-shared-vllm | run-20261022T020900Z-074b77966a | B3 RLCR-matched: fresh LoRA from RLVR, kappa=1 (--pg-balance rlcr), W=0, floor 0, lr 3e-5, exact, 8 rollouts, 300 steps, gen dev every 50 (stability watch) | ok | — |
| 2026-10-22 | rlcr-hotpot-rlvr-frozen | run-20261022T052518Z-5037ffe471 | leader config rerun s0, 120 steps, dev eval every 5 (250 qs): does confidence drop together before it separates? | cancelled | — |
| 2026-10-22 | rlcr-hotpot-rlvr-frozen | run-20261022T052752Z-27ddbd7324 | leader config rerun s0, 200 steps, progressive first-pass readout with conditional means, dev every 25 (250 qs) | cancelled | — |
| 2026-10-22 | rlcr-hotpot-rlvr-frozen | run-20261022T053322Z-097d8d29a2 | leader config rerun s0 (same as 27ddbd7324) plus progressive level_p, 200 steps, dev every 25 (250 qs) | ok | — |
| 2026-10-22 | rlcr-shared-vllm | run-20261022T060736Z-061c0a46b5 | B3 RLCR-matched lr arm: kappa=1 W0 F0 exact, lr 0.0001, 150 steps (paired with 074b77966a) | ok | — |
| 2026-10-22 | rlcr-shared-vllm | run-20261022T060736Z-6e034f571a | B3 RLCR-matched lr arm: kappa=1 W0 F0 exact, lr 0.0003, 150 steps (paired with 074b77966a) | cancelled | — |
| 2026-10-22 | rlcr-shared-vllm | run-20261022T073132Z-47cdc169bf | Stage B C: kappa=1 W0 F0 exact lr 1e-4, 300 steps (baseline) | ok | — |
| 2026-10-22 | rlcr-shared-vllm | run-20261022T073132Z-e237a8ce4e | Stage B B: kappa=1 W0.02 F0 exact lr 1e-4, 300 steps | ok | — |
| 2026-10-22 | rlcr-shared-vllm | run-20261022T073132Z-2a0f50c3c1 | Stage B A: kappa=1 W0 F0 exact lr 1e-4, 16 questions x 8 per step, 300 steps | cancelled | — |
| 2026-10-22 | rlcr-shared-vllm | run-20261022T073133Z-3496b54390 | Stage B W sweep: kappa=1 W0.005 F0 exact lr 1e-4, 300 steps | ok | — |
| 2026-10-22 | rlcr-shared-vllm | run-20261022T073133Z-57e72ca9b6 | Stage B W sweep: kappa=1 W0.05 F0 exact lr 1e-4, 300 steps | ok | — |
| 2026-10-22 | rlcr-shared-vllm | run-20261022T125037Z-7e1a81fded | Stage B B seed 1: kappa=1 W0.02 F0 exact lr 1e-4, 300 steps (replicate of e237a8ce4e) | ok | — |
| 2026-10-22 | rlcr-shared-vllm | run-20261022T151159Z-e83b1212b9 | Stage B: kappa=1 W0.02 F0 exact lr 1e-4, 16 questions x 8 per step, 300 steps (A with W) | ok | — |
| 2026-10-23 | rlcr-shared-vllm | run-20261023T020929Z-7d7d921f17 | gen check (dev+paper test, greedy) of 16x8 W0.02 run e83b1212b9 | ok | — |
| 2026-10-23 | rlcr-shared-vllm | run-20261023T020929Z-5065b72a41 | Stage B: kappa=1 W0.02 F0 exact lr 1e-4, 16x8 per step, 300 steps, seed 1 (repeat of e83b1212b9, SNR logging fixed) | ok | — |
| 2026-10-23 | rlcr-shared-vllm | run-20261023T025251Z-eecb98a007 | Stage B continue run-20261022T151159Z-e83b1212b9 (16x8 W0.02 lr1e-4 seed 0) for 300 more steps (600 total), then gen check | ok | — |
| 2026-10-23 | rlcr-shared-vllm | run-20261023T025251Z-dbed015d68 | Stage B continue run-20261023T020929Z-5065b72a41 (16x8 W0.02 lr1e-4 seed 1) for 300 more steps (600 total), then gen check | ok | — |
| 2026-10-23 | rlcr-shared-vllm | run-20261023T163342Z-84ac2d6840 | Stage B SAMPLED arm (RLCR k=1): kappa=1 W0.02 lr1e-4, 16x8 per step, 300 steps, seed 0, then gen check; vs exact e83b1212b9/5065b72a41 | ok | — |
| 2026-10-24 | rlcr-shared-vllm | run-20261023T163342Z-c2791381e8 | Stage B SAMPLED arm (RLCR k=1): kappa=1 W0.02 lr1e-4, 16x8 per step, 300 steps, seed 1, then gen check; vs exact e83b1212b9/5065b72a41 | ok | — |
| 2026-10-24 | rlcr-shared-vllm | run-20261024T033137Z-6f14d21b79 | Stage B: LoRA rank 8 (vs 4), exact kappa=1 W0.02 lr 1e-4, 16x8, 300 steps, seed 0, with gen eval | ok | — |
| 2026-10-25 | rlcr-hotpot-base-cache | run-20261025T023323Z-bccf3eeb46 | Qwen2.5-7B base (RLCR/RLVR hotpot start) rollouts under tabc_long: fresh test/dev greedy, train 2000x8 T=0.7 | ok | — |
| 2026-10-25 | rlcr-base-smoke | run-20261025T024042Z-307cb52aa0 | memory/time smoke: Qwen2.5-7B base start, RLCR train questions, 16x32 rollouts, 20 steps exact | failed | — |
| 2026-10-25 | rlcr-shared-vllm | run-20261025T041032Z-21762bd1ad | RLVR start, exact, lr 1e-4, 16x32 rollouts, 15-step warmup, 300 steps | cancelled | — |
| 2026-10-25 | rlcr-shared-vllm | run-20261025T041257Z-f5eddb149c | RLVR start, sampled k=1 (RLCR), policy T 0.7 all tokens, lr 5e-5, 16x32, 15-step warmup, 300 steps | failed | — |
| 2026-10-25 | rlcr-shared-vllm | run-20261025T041257Z-15b2ef9593 | RLVR start, exact, policy T 0.7 all tokens, lr 1e-4, 16x32, 15-step warmup, 300 steps | cancelled | — |
| 2026-10-25 | rlcr-shared-vllm | run-20261025T041837Z-b1780537fc | check: split-group answer-pg (micro 4) matches one forward (micro 8), exact T0.7, step-1 grads | failed | — |
| 2026-10-25 | rlcr-shared-vllm | run-20261025T042441Z-1c8922913c | RLVR start, sampled k=1 (RLCR), policy T 0.7 all tokens, lr 5e-5, 16x32 (micro 8), 15-step warmup, 300 steps | failed | — |
| 2026-10-25 | rlcr-shared-vllm | run-20261025T042441Z-45df0fb1f7 | RLVR start, exact, policy T 0.7 all tokens, lr 1e-4, 16x32 (micro 8), 15-step warmup, 300 steps | cancelled | — |
| 2026-10-25 | rlcr-shared-vllm | run-20261025T043042Z-c1eb829961 | RLVR start, sampled k=1 (RLCR), policy T 0.7 all tokens, lr 5e-5, 16x32 (parts of 8 / 2500 tok), 15-step warmup, 300 steps | cancelled | — |
| 2026-10-25 | rlcr-shared-vllm | run-20261025T050932Z-7303e8a052 | ablation: training-accuracy drop after tonight changes (code drift / policy T / split / 32 rollouts), 12 steps each | ok | — |
| 2026-10-25 | rlcr-shared-vllm | run-20261025T062649Z-7e4af6c1a2 | check: step-1 listed mass by config (sampled/exact x policy T x 32 split) | cancelled | — |
| 2026-10-25 | rlcr-exact-tts | run-20261025T205330Z-c7100ed984 | smoke: k=4 rollouts x3 per test set + exact conf T=1/0.7 | ok | — |
| 2026-10-25 | rlcr-exact-tts | run-20261025T205530Z-37414a610c | k=32 T=0.7 rollouts on RLCR test 1000 + paper 500, exact conf T=1/0.7 (+greedy 500) | ok | — |
| 2026-10-27 | rlcr-loo-agreement | run-20261026T213847Z-4ea76edad5 | RLVR-hotpot rollouts, 32 per question at T=0.7, 4000 fresh-train questions, output in /home/rrenaud/gpuq-runs/rlcr-loo-agreement/cache-k32-4k (multi-head runs at 16 and 32 rollouts) | ok | — |
| 2026-10-27 | rlcr-loo-agreement | run-20261026T214154Z-cd0747b818 | smoke: --objective heads, 4 parallel heads, 10 steps x2 (cached ref + micro-batch 4; live ref + max-rollouts 4) | ok | — |
| 2026-10-27 | rlcr-loo-agreement | run-20261027T004736Z-d6e2acc3aa | multi-head Stage A at scale: 4 parallel heads (exact/rps x correct/agree), 1 adapter, 4000 questions x first 16 of 32 rollouts, 1000 steps x 4 q, warm 0.1x50, live ref | ok | — |
| 2026-10-27 | rlcr-loo-agreement | run-20261027T061936Z-b8f0606cd0 | TTS: score 1500 dev/test questions x 8 samples with the 4k x 16 multi-head adapter's 4 heads, for the answer re-ranker | ok | — |
| 2026-10-27 | rlcr-loo-agreement | run-20261027T061946Z-5502f6c552 | multi-head Stage A at scale: 4 parallel heads (exact/rps x correct/agree), 1 adapter, 4000 questions x first 32 of 32 rollouts, 1000 steps x 4 q, warm 0.1x50, live ref, per-row q log (resubmitted behind the TTS scoring) | ok | — |
| 2026-10-27 | rlcr-loo-agreement | run-20261027T164807Z-97799c6519 | TTS: score 1500 dev/test questions x 8 samples with the 4k x 32 multi-head adapter's 4 heads, for the answer re-ranker | ok | — |
| 2026-11-03 | rlcr-preempt-smoke | run-20261103T085352Z-c930bb696b | preempt/resume smoke: Stage A 4 steps uninterrupted vs preempted+resumed; Stage B online 3 steps preempted+resumed | ok | — |
| 2026-11-03 | rlcr-prereg-smoke | run-20261103T103207Z-b85dfa3e22 | prereg pipeline smoke: A/B payloads at a few steps, dev evals, evaluator resume, reference regen | ok | step4 0.399 / 0.563 |
| 2026-11-03 | digit-probe | run-20261103T210102Z-e8fc6c31c1 | step-0 single-digit confidence probe: RLVR/RLCR hotpot x digit/rlcr prompt, 500 dev x k4 | ok | — |
| 2026-11-03 | digit-trl-smoke | run-20261103T211248Z-f406f7d242 | TRL DigitConfidenceGRPOTrainer smoke: Qwen2.5-1.5B-Instruct LoRA, hotpot, exact(own pass)/exact(old pass)/sampled x 10 steps | ok | — |
| 2026-11-03 | digit-verl-smoke | run-20261103T211832Z-ff81a24ebe | verl 0.9 GRPO + verl_digit_confidence patches: Qwen2.5-1.5B-Instruct LoRA, hotpot, 10 steps | ok | — |
| 2026-11-03 | digit-verl-smoke | run-20261103T213422Z-107ad46c9a | verl smoke retry on legacy trainer (use_v1=False; v1 needs transfer_queue) | failed | — |
| 2026-11-03 | digit-trl-smoke | run-20261103T213422Z-af270dba3d | TRL exact reusing old-policy pass (steps_per_generation 2), batch 8 to fit | ok | — |
| 2026-11-04 | digit-verl-smoke | run-20261103T213551Z-8d87602709 | verl smoke on the v1 trainer (TransferQueue) with verl_digit_confidence v1 hooks | cancelled | — |
| 2026-11-04 | digit-verl-smoke | run-20261104T030606Z-60f8231b9f | verl digit-conf smoke use_v1=False (safetensors load, 40m cap) | cancelled | — |
| 2026-11-04 | digit-verl-smoke | run-20261104T033517Z-168146e028 | verl digit-conf smoke use_v1=False (0.5B full FT, 25m cap) | cancelled | — |
| 2026-11-04 | rlcr-prereg-ref | run-20261103T222843Z-f48c2a7e5c | prereg@ea04a2b refs dev | ok | — |
| 2026-11-04 | rlcr-prereg-A | run-20261103T222843Z-200eb082f1 | prereg@ea04a2b A0 exact | ok | step1000 0.180 / 0.846 |
| 2026-11-04 | rlcr-prereg-A | run-20261103T222843Z-7cacfb9fe6 | prereg@ea04a2b A0 sampled | ok | step1000 0.225 / 0.808 |
| 2026-11-04 | rlcr-prereg-A | run-20261103T222843Z-80e8675ea0 | prereg@ea04a2b A1 exact | ok | step1000 0.164 / 0.834 |
| 2026-11-04 | rlcr-prereg-A | run-20261103T222844Z-49eaf5cf2a | prereg@ea04a2b A1 sampled | ok | step1000 0.165 / 0.833 |
| 2026-11-04 | rlcr-prereg-A | run-20261103T222844Z-9d2314faca | prereg@ea04a2b A2 exact | ok | step1000 0.153 / 0.852 |
| 2026-11-04 | rlcr-prereg-A | run-20261103T222844Z-64a86c65de | prereg@ea04a2b A2 sampled | ok | step1000 0.192 / 0.817 |
| 2026-11-04 | rlcr-prereg-A | run-20261103T222844Z-66520a63f4 | prereg@ea04a2b A3 exact | ok | step1000 0.169 / 0.826 |
| 2026-11-05 | rlcr-prereg-A | run-20261103T222844Z-86cca6dbca | prereg@ea04a2b A3 sampled | ok | step1000 0.162 / 0.838 |
| 2026-11-05 | rlcr-prereg-A | run-20261103T222844Z-6984ce4622 | prereg@ea04a2b A4 exact | ok | step1000 0.208 / 0.800 |
| 2026-11-05 | rlcr-prereg-A | run-20261103T222844Z-2b9d6e245a | prereg@ea04a2b A4 sampled | ok | step1000 0.256 / 0.502 |
| 2026-11-05 | digit-verl-smoke | run-20261105T055335Z-8c7c6a2f1f | verl digit-conf smoke use_v1=False (0.5B full FT, tied-sync patch, 25m cap) | failed | — |
| 2026-11-05 | digit-verl-smoke | run-20261105T055335Z-568d3839e4 | verl digit-conf smoke use_v1=True (0.5B full FT, tied-sync patch, 25m cap) | failed | — |
| 2026-11-05 | digit-verl-smoke | run-20261105T055653Z-a2d10c7d05 | verl digit-conf smoke use_v1=False (0.5B full FT, no-flash-attn shim, micro 1, 25m cap) | failed | — |
| 2026-11-05 | digit-verl-smoke | run-20261105T055653Z-68873b3068 | verl digit-conf smoke use_v1=True (0.5B full FT, no-flash-attn shim, micro 1, 25m cap) | ok | — |
| 2026-11-05 | digit-verl-smoke | run-20261105T055826Z-9a1009d6f4 | verl digit-conf smoke use_v1=False (digit ids as tuple) | ok | — |
| 2026-11-05 | digit9-smoke | run-20261105T064103Z-00ffa294ad | smoke: digit9 scorer (single digit, re-posed rows), 10 steps each objective | ok | — |
| 2026-11-05 | rlcr-prereg-A | run-20261103T222844Z-726e28c189 | prereg@ea04a2b A5 exact | ok | step1000 0.186 / 0.821 |
| 2026-11-05 | rlcr-prereg-A | run-20261103T222844Z-e999f084bb | prereg@ea04a2b A5 sampled | ok | step1000 0.176 / 0.821 |
| 2026-11-05 | rlcr-prereg-A | run-20261103T222845Z-a85c0dd7fa | prereg@ea04a2b A6 exact | ok | step1000 0.163 / 0.834 |
| 2026-11-05 | rlcr-prereg-A | run-20261103T222845Z-91ed32311f | prereg@ea04a2b A6 sampled | ok | step1000 0.178 / 0.801 |
| 2026-11-05 | rlcr-prereg-B | run-20261103T222845Z-45a230b057 | prereg@ea04a2b B0 exact | ok | step600 0.178 / 0.816 |
| 2026-11-06 | rlcr-prereg-B | run-20261103T222845Z-c337eaf8f4 | prereg@ea04a2b B0 sampled | ok | step600 0.198 / 0.787 |
| 2026-11-06 | rlcr-prereg-B | run-20261103T222845Z-9ed83820d3 | prereg@ea04a2b B1 exact | ok | step600 0.172 / 0.812 |
| 2026-11-06 | rlcr-prereg-B | run-20261103T222845Z-fe31cb2d94 | prereg@ea04a2b B1 sampled | ok | step600 0.205 / 0.744 |
| 2026-11-06 | rlcr-prereg-B | run-20261103T222845Z-924698fd06 | prereg@ea04a2b B2 exact | ok | step600 0.158 / 0.846 |
| 2026-11-07 | rlcr-prereg-B | run-20261103T222845Z-dbf0c5a301 | prereg@ea04a2b B2 sampled | ok | step600 0.178 / 0.808 |
| 2026-11-07 | rlcr-prereg-B | run-20261103T222845Z-3ebfa9f968 | prereg@ea04a2b B3 exact | ok | step600 0.190 / 0.822 |
| 2026-11-07 | rlcr-prereg-B | run-20261103T222845Z-9d65bdde51 | prereg@ea04a2b B3 sampled | ok | step600 0.249 / 0.502 |
| 2026-11-08 | rlcr-prereg-B | run-20261103T222845Z-89d08c41e9 | prereg@ea04a2b B4 exact | ok | step600 0.162 / 0.840 |
| 2026-11-08 | rlcr-prereg-B | run-20261103T222846Z-a76e31d4f8 | prereg@ea04a2b B4 sampled | ok | step600 0.214 / 0.743 |
| 2026-11-11 | digit9-prereg | run-20261111T054306Z-a47b219d83 | digit9: top-64 ref cache, 4k train rows under digit prompt | ok | — |
| 2026-11-11 | digit9-prereg | run-20261111T054341Z-79930ecdf9 | digit9 prereg plumbing smoke (A2 exact, 4 steps + dev eval) | ok | step4 0.440 / 0.530 |
| 2026-11-11 | digit9-prereg | run-20261111T054341Z-2201e71c9a | digit9 prereg Stage A: A2 exact (best exact at 2h) | ok | step1000 0.171 / 0.820 |
| 2026-11-11 | digit9-prereg | run-20261111T054341Z-541ebf84fe | digit9 prereg Stage A: A3 sampled (best sampled at 2h) | ok | step1000 0.185 / 0.802 |
| 2026-11-11 | rlcr-prereg-test | run-20261110T212215Z-b8fd70b9f4 | prereg@5d40391 test phase (selections.json) | ok | — |
| 2026-11-11 | rlcr-prereg-ref | run-20261110T212215Z-60d127ac78 | prereg@5d40391 refs test | ok | — |
| 2026-11-12 | rlcr-prereg-A | run-20261110T212237Z-3e9453e9de | prereg@5d40391 A2r1 exact | ok | step1000 0.168 / 0.832 |
| 2026-11-12 | rlcr-prereg-A | run-20261110T212237Z-7656f17798 | prereg@5d40391 A2r2 exact | ok | step1000 0.172 / 0.820 |
| 2026-11-12 | digit9-prereg | run-20261112T032643Z-c3d8ec1193 | digit9-stop prereg plumbing smoke (A2 exact, 4 steps + dev eval) | ok | step4 0.425 / 0.530 |
| 2026-11-12 | digit9-prereg | run-20261112T032643Z-73b93357e0 | digit9-stop prereg Stage A: A2 exact (tail scored) | ok | step1000 0.164 / 0.835 |
| 2026-11-12 | rlcr-prereg-A | run-20261110T212237Z-bdb33349cb | prereg@5d40391 A3r1 sampled | ok | step1000 0.178 / 0.806 |
| 2026-11-12 | rlcr-prereg-A | run-20261110T212237Z-ef8e0a05f7 | prereg@5d40391 A3r2 sampled | ok | step1000 0.151 / 0.845 |
| 2026-11-12 | rlcr-prereg-B | run-20261110T212238Z-0c3962510e | prereg@5d40391 B0r1 sampled | ok | step600 0.174 / 0.812 |
| 2026-11-12 | rlcr-prereg-B | run-20261110T212238Z-1f9422108a | prereg@5d40391 B0r2 sampled | ok | step600 0.181 / 0.801 |
| 2026-11-13 | rlcr-prereg-B | run-20261110T212238Z-905269e6e5 | prereg@5d40391 B2r1 exact | ok | step600 0.172 / 0.823 |
| 2026-11-13 | rlcr-prereg-B | run-20261110T212238Z-6b0292e176 | prereg@5d40391 B2r2 exact | ok | step600 0.156 / 0.845 |
| 2026-11-13 | rlcr-prereg-test | run-20261113T162313Z-b0c51a9391 | prereg@3602813 test: replicate checkpoints (11 new) | ok | — |
| 2026-11-14 | rlcr-released-exact | run-20261114T175353Z-de84ae138d | SMOKE exact vs sampled conf + Var_q on 4 released RLCR/RLVR ckpts (8 q each) | ok | — |
| 2026-11-14 | rlcr-released-exact | run-20261114T175558Z-fc43cac4c5 | exact vs sampled conf (Brier/logloss/AUROC) + Var_q, 4 released RLCR/RLVR ckpts, greedy test rollouts | ok | — |
| 2026-11-16 | rlcr-prereg-exact-readout | run-20261116T034532Z-60ba927bdf | SMOKE exact readout of prereg evals (1 ref + 2 ckpts x 8 q) | ok | — |
| 2026-11-17 | rlcr-prereg-exact-readout | run-20261116T064513Z-9c68781b76 | exact readout of all 443 prereg evals (425 ckpts dev+test, refs): training vs inference share of exact's gain | failed | — |
| 2026-11-17 | rlcr-prereg-exact-readout | run-20261117T113251Z-88013f1a60 | resume: last 12 reference sets (Qwen2.5-7B, RLCR) after OOM on base switch | ok | — |
| 2026-11-19 | rlcr-prereg-C-smoke | run-20261119T044914Z-c33c2101c7 | smoke C0 exact (RLCR start plumbing) | ok | step2 0.183 / 0.799 |
| 2026-11-19 | rlcr-prereg-C-smoke | run-20261119T044914Z-1307a1eb17 | smoke C0 sampled (RLCR start plumbing) | ok | step2 0.184 / 0.796 |
| 2026-11-20 | rlcr-init-pilot | run-20261119T045129Z-38388faf93 | pilot RLCR-start exact lr 2.2e-05 W 0.0067 s900 (center 3e-5/0.01) | ok | step150 0.185 / 0.791 |
| 2026-11-20 | rlcr-init-pilot | run-20261119T045130Z-4311d04386 | pilot RLCR-start exact lr 9e-05 W 0.02 s901 (center 1e-4/0.02) | ok | step150 0.183 / 0.797 |
| 2026-11-20 | rlcr-init-pilot | run-20261119T045130Z-b86c448b71 | pilot RLCR-start exact lr 0.00016 W 0.0043 s902 (center 2.4e-4/0.0054) | ok | step150 0.179 / 0.800 |
| 2026-11-20 | rlcr-init-pilot | run-20261119T045130Z-4aad5693df | pilot RLCR-start exact lr 0.00033 W 0.023 s903 (center 2.4e-4/0.04) | ok | step150 0.177 / 0.807 |
| 2026-11-21 | rlcr-prereg-C | run-20261120T170849Z-390db7df09 | prereg@247f8ca C0 exact | ok | step600 0.170 / 0.823 |
| 2026-11-21 | rlcr-prereg-C | run-20261120T170849Z-00d95c574b | prereg@247f8ca C0 sampled | ok | step600 0.189 / 0.811 |
| 2026-11-21 | rlcr-prereg-C | run-20261120T170849Z-96202e892a | prereg@247f8ca C1 exact | ok | step600 0.171 / 0.818 |
| 2026-11-22 | rlcr-prereg-C | run-20261120T170849Z-479f68005d | prereg@247f8ca C1 sampled | ok | step600 0.192 / 0.783 |
| 2026-11-22 | rlcr-prereg-C | run-20261120T170849Z-0cf67d36ee | prereg@247f8ca C2 exact | ok | step600 0.177 / 0.814 |
| 2026-11-22 | rlcr-prereg-C | run-20261120T170849Z-3dacc500e7 | prereg@247f8ca C2 sampled | ok | step600 0.189 / 0.793 |
| 2026-11-23 | rlcr-synth-randint | run-20261123T042418Z-fc37d54b76 | synth random-int: smoke (base eval + 2 steps exact/sampled + ckpt eval) | ok | — |
| 2026-11-23 | rlcr-synth-randint | run-20261123T043128Z-3704bf0f33 | synth random-int: base RLVR-hotpot eval (128 prompts x 32) | failed | — |
| 2026-11-23 | rlcr-synth-randint | run-20261123T043129Z-3ed4def527 | synth random-int: exact s0, 400 steps @3f09139 | cancelled | — |
| 2026-11-23 | rlcr-synth-randint | run-20261123T043129Z-3126e0c6e3 | synth random-int: sampled s0, 400 steps @3f09139 | cancelled | — |
| 2026-11-23 | rlcr-synth-randint | run-20261123T043623Z-feb7420820 | synth random-int: base RLVR-hotpot eval, retry after OOM fix | ok | — |
| 2026-11-23 | rlcr-synth-randint | run-20261123T052611Z-1007fc1ef5 | synth random-int: eval of exact s0 ckpts 50,100 (run stopped at ~150, converged) | ok | — |
| 2026-11-23 | rlcr-synth-randint | run-20261123T052611Z-df28e82294 | synth random-int: exact s1, 150 steps @1acfecd | ok | — |
| 2026-11-23 | rlcr-synth-randint | run-20261123T060036Z-483057e06d | synth random-int: eval of sampled s0 ckpts 50,100 (stopped, converged) | ok | — |
| 2026-11-23 | rlcr-synth-randint | run-20261123T060036Z-1ae5d1e7fb | synth random-int: sampled s1, 150 steps @1acfecd | ok | — |
| 2026-11-23 | rlcr-prereg-C | run-20261120T170850Z-4fc88f87d0 | prereg@247f8ca C3 exact | ok | step600 0.185 / 0.795 |
| 2026-11-23 | rlcr-prereg-C | run-20261120T170850Z-5b407bb3a6 | prereg@247f8ca C3 sampled | ok | step600 0.176 / 0.811 |
| 2026-11-24 | rlcr-prereg-C | run-20261120T170850Z-729b5cf52f | prereg@247f8ca C4 exact | ok | step600 0.175 / 0.813 |
| 2026-11-24 | rlcr-prereg-C | run-20261120T170850Z-1e7457639a | prereg@247f8ca C4 sampled | ok | step600 0.180 / 0.801 |
| 2026-11-25 | rlcr21-smoke | run-20261125T190754Z-b2ca238df3 | rlcr21 plumbing smoke (scorer check RLCR/RLVR, A2+C0 exact few steps) @8760804+wip | ok | step4 0.416 / 0.537 |
| 2026-11-26 | rlcr21-A | run-20261125T191445Z-dba390183b | rlcr21@d89c97a A1 exact steps 200 (paired w/ rlcr11 prereg-A A1), gated on smoke | ok | step200 0.220 / 0.746 |
| 2026-11-26 | rlcr21-A | run-20261125T191445Z-00c01294ee | rlcr21@d89c97a A0 exact steps 200 (paired w/ rlcr11 prereg-A A0), gated on smoke | ok | step200 0.185 / 0.793 |
| 2026-11-26 | rlcr21-A | run-20261125T191446Z-b650f0b60e | rlcr21@d89c97a A2 exact steps 1000 (paired w/ rlcr11 prereg-A A2), gated on smoke | ok | step1000 0.163 / 0.837 |
| 2026-11-26 | rlcr21-A | run-20261126T030942Z-80b1a0c088 | rlcr21@d89c97a A2r1 exact full (paired w/ rlcr11 prereg-A A2r1) | ok | step1000 0.171 / 0.831 |
| 2026-11-26 | rlcr21-A | run-20261126T030943Z-3da62f73c4 | rlcr21@d89c97a A2r2 exact full (paired w/ rlcr11 prereg-A A2r2) | ok | step1000 0.177 / 0.811 |
| 2026-11-26 | rlcr21-smoke | run-20261126T031720Z-26ec078b30 | rlcr21@550c2ec Stage B smoke (B2 exact, 2 steps) | ok | step2 0.424 / 0.533 |
| 2026-11-26 | rlcr21-B | run-20261126T031720Z-416932e61c | rlcr21@550c2ec B2 exact online from RLVR (paired w/ rlcr11 prereg-B B2), gated on smoke | ok | step600 0.160 / 0.846 |
| 2026-11-26 | rlcr21-B | run-20261126T031720Z-cdc0cd2023 | rlcr21@550c2ec B2r1 exact online from RLVR (paired w/ rlcr11 prereg-B B2r1), gated on smoke | cancelled | — |
| 2026-11-27 | poker-zeroshot | run-20261127T084230Z-5edc7839f2 | poker equity zero-shot SMOKE (4 spots, k2, base+RLCR) | failed | — |
| 2026-11-27 | poker-zeroshot | run-20261127T084446Z-11ad7cfb81 | poker equity zero-shot SMOKE retry (symlink fix) | ok | — |
| 2026-11-27 | poker-zeroshot | run-20261127T084839Z-797deefb9f | poker equity zero-shot, claim format, dev 500 x k8: Qwen2.5-7B base, RLVR, released RLCR | preempted | — |
| 2026-11-27 | ideal-gpu | run-20261127T091131Z-0e283b48ce | tk/ideal_gpu.py: packed-tree flex expected-reward call vs per-sequence (tinker, all-paths); check + bench at rlcr11 step shape | failed | — |
| 2026-11-27 | poker-zeroshot | run-20261127T091139Z-3be6efd1a5 | poker equity zero-shot, claim format, dev 500 x k8: Qwen2.5-7B base, RLVR, released RLCR [resubmitted after ideal-gpu priority run] | preempted | — |
| 2026-11-27 | ideal-gpu | run-20261127T091259Z-07b511b863 | tk/ideal_gpu.py retry (flex recompile-limit OOM fixed): check + bench at rlcr11 step shape | ok | — |
| 2026-11-27 | poker-zeroshot | run-20261127T091259Z-bc5d9cbbe0 | poker equity zero-shot, claim format, dev 500 x k8: Qwen2.5-7B base, RLVR, released RLCR [resubmitted after ideal-gpu priority run] | ok | — |
| 2026-11-27 | poker-zeroshot | run-20261127T091259Z-2749cd5943 | poker equity zero-shot, rlcr format, dev 500 x k8: Qwen2.5-7B base, RLVR, released RLCR [resubmitted after ideal-gpu priority run] | ok | — |
| 2026-11-27 | pitfalls-smoke | run-20261127T091259Z-e73495e7d4 | pitfalls-sustech@8760804+dirty: filter refill (exact, sampled) + warm-ce smoke, 2 steps each [resubmitted after ideal-gpu priority run] | ok | — |
| 2026-11-27 | pitfalls-smoke | run-20261127T095517Z-3cde7e454a | pitfalls-sustech@4eb0952: filter refill (exact, sampled) + warm-ce smoke, 2 steps each (retry: PYTHONPATH) | ok | step2 0.484 / 0.522 |
| 2026-11-27 | poker-zeroshot | run-20261127T111140Z-9d0258f4f2 | easy ladder zero-shot SMOKE (14 spots, k2, RLCR) | ok | — |
| 2026-11-27 | poker-zeroshot | run-20261127T111811Z-0b26a0ff91 | easy ladder zero-shot: 7 games x 300 dev x k4, Qwen2.5-7B base / RLVR / released RLCR | ok | — |
| 2026-11-27 | rlcr-prereg-smoke | run-20261127T114102Z-0958c5d7a5 | dev2 eval smoke (8 q, 1 ckpt) | ok | — |
| 2026-11-27 | rlcr-prereg-B-dev2 | run-20261127T122515Z-259cbe1b96 | prereg@539cb55 dev2 steps 400-600, 8 B0/B2 runs | ok | — |
| 2026-11-27 | rlcr-prereg-ref | run-20261127T122515Z-ea03f5e97a | prereg@539cb55 reference panel dev2 | ok | — |
| 2026-11-27 | pitfalls-B | run-20261127T102332Z-502fa088a1 | pitfalls-sustech@31de01c sampled warm-ce 1x50 seed 200 (pair: prereg-B B0 sampled) | ok | step600 0.185 / 0.785 |
| 2026-11-28 | pitfalls-B | run-20261127T102333Z-2886237f02 | pitfalls-sustech@31de01c sampled warm-ce 1x50 seed 1200 (pair: prereg-B B0r1 sampled) | ok | step600 0.184 / 0.793 |
| 2026-11-28 | rlcr-online-pava | run-20261128T142133Z-fbfd10c808 | smoke: --pava-half-life, Stage C recipe, 10 steps x 2 arms | ok | — |
| 2026-11-28 | rlcr-online-pava | run-20261128T142831Z-5f117472bc | smoke retry: eval table on CPU fix | ok | — |
| 2026-11-28 | rlcr-online-pava | run-20261128T145959Z-692cff01da | smoke: pava_run.sh A0 sampled (offline) + B2 exact (online), SMOKE=1, @afdaa85 | ok | step4 0.429 / 0.524 |
| 2026-11-28 | rlcr-online-pava | run-20261128T150000Z-1e2209ada1 | A0 exact --pava-half-life 40 (offline; baseline = prereg A0 exact) @afdaa85 | ok | step1000 0.367 / 0.648 |
| 2026-11-28 | rlcr-online-pava | run-20261128T150000Z-148a51604a | A0 sampled --pava-half-life 40 (offline; baseline = prereg A0 sampled) @afdaa85 | ok | step1000 0.362 / 0.503 |
| 2026-11-29 | rlcr-online-pava | run-20261128T150000Z-3100078087 | B2 exact --pava-half-life 10 (online; baseline = prereg B2 exact) @afdaa85 | ok | step600 0.177 / 0.829 |
| 2026-11-29 | rlcr-online-pava | run-20261128T150000Z-6c52551be3 | B2 sampled --pava-half-life 10 (online; baseline = prereg B2 sampled) @afdaa85 | ok | step600 0.472 / 0.500 |
| 2026-11-29 | pitfalls-smoke | run-20261128T152229Z-cf5a482309 | pitfalls-sustech@31de01c: exact + warm-ce 0.1 smoke, 2 steps + dev eval | ok | step2 0.468 / 0.542 |
| 2026-11-29 | pitfalls-B | run-20261127T102333Z-526c232efe | pitfalls-sustech@31de01c exact refill seed 200 (pair: prereg-B B0 exact) | failed | — |
| 2026-11-29 | rlcr-prereg-B | run-20261127T113033Z-94ca2d6060 | prereg@8760804 B0r1 exact | ok | step600 0.170 / 0.826 |
| 2026-11-30 | pitfalls-smoke | run-20261130T025924Z-496ddf2eda | pitfalls-sustech@31de01c: online rps (correct target) smoke, 2 steps + trainer dev eval + prereg dev eval | failed | — |
| 2026-11-30 | pitfalls-B | run-20261130T025924Z-350c7c2bdd | pitfalls-sustech@31de01c online rps (correct target, format eps 0.5), answer reward exact, seed 200 (pair: prereg-B B0 exact; gated on smoke run-20261130T025924Z-496ddf2eda) | failed | — |
| 2026-11-30 | pitfalls-smoke | run-20261130T030100Z-db7d53f459 | pitfalls-sustech@3cd36d6: online rps (correct target) smoke, 2 steps + trainer dev eval + prereg dev eval (retry: pg-reward) | ok | step2 0.477 / 0.522 |
| 2026-11-30 | pitfalls-B | run-20261130T030100Z-cef2715b08 | pitfalls-sustech@3cd36d6 online rps (correct target, format eps 0.5), answer reward exact, seed 200 (pair: prereg-B B0 exact; gated on smoke run-20261130T030100Z-db7d53f459) | ok | step600 0.196 / 0.773 |
| 2026-11-30 | rlcr-prereg-B | run-20261127T113033Z-b059b66262 | prereg@8760804 B0r2 exact | ok | step600 0.172 / 0.829 |
| 2026-11-30 | rlcr-prereg-B | run-20261127T113624Z-5f9ce1ecfe | prereg@8760804 B0r3 exact | ok | step600 0.164 / 0.837 |
| 2026-12-01 | rlcr-prereg-B | run-20261127T113624Z-2f428c325a | prereg@8760804 B0r3 sampled | ok | step600 0.182 / 0.785 |
| 2026-12-01 | digit9-prereg-B | run-20261201T044912Z-e7274f6ac3 | digit9-stop Stage B plumbing smoke (B2 exact, 2 steps + dev eval) | ok | step2 0.428 / 0.544 |
| 2026-12-01 | digit9-prereg-B | run-20261201T044912Z-fb91af2b98 | digit9-stop Stage B plumbing smoke (B0 sampled, 2 steps + dev eval) | ok | step2 0.457 / 0.528 |
| 2026-12-01 | rlcr-prereg-B | run-20261127T113625Z-b9706fe940 | prereg@8760804 B0r4 exact | ok | step600 0.175 / 0.829 |
| 2026-12-01 | digit9-prereg-B | run-20261201T051134Z-f4ce4fc0e4 | digit9-stop@de36624 Stage B B2 exact (rlcr11 picks; pairs with prereg-B B2 rlcr11) | ok | step600 0.186 / 0.820 |
| 2026-12-01 | digit9-prereg-B | run-20261201T051134Z-517ab6a63f | digit9-stop@de36624 Stage B B0 sampled (rlcr11 picks; pairs with prereg-B B0 rlcr11) | ok | step600 0.234 / 0.713 |
| 2026-12-02 | bitwise-conf-format | run-20261202T030530Z-6a553346c4 | binary confidence format probe: 8 formats x 200 RLCR-math dev rollouts, teacher-forced trie scoring | ok | — |
| 2026-12-02 | bitwise-conf-format | run-20261202T033439Z-7d31d6a365 | format probe on RLVR-math: 8 formats x 297 words-only control analyses | ok | — |
| 2026-12-02 | bitwise-conf-format | run-20261202T035016Z-aa8e5d68ea | bits_tag example sensitivity (none/1011/0011/1101/0110) on RLCR-math 200 + RLVR-math 297 dev | ok | — |
| 2026-12-02 | bitwise-conf-format | run-20261202T041904Z-b6c71280b0 | format probe on HotpotQA: RLVR-hotpot + RLCR-hotpot, 300 dev each, 14 formats | ok | — |
| 2026-12-02 | bitwise-conf-stageA | run-20261202T044622Z-52b5060275 | smoke: rlcr11 vs rlcr11-pause8 Stage A, 4 steps | ok | — |
| 2026-12-02 | bitwise-conf-format | run-20261202T044824Z-6e34ace7a4 | HotpotQA: is bits 0100 mode a copy of the 4-bits placeholder? 3 prompt variants x 2 models | ok | — |
| 2026-12-02 | bitwise-conf-stageA | run-20261202T045931Z-008d700d71 | smoke: bits4 ref cache (20 questions) + 4 Stage A steps | ok | — |
| 2026-12-02 | bitwise-conf-stageA | run-20261202T045935Z-3f62978304 | Stage A A2 exact rlcr11 seed 102 (pause vs no-pause screen), dev eval every 100 | ok | — |
| 2026-12-02 | bitwise-conf-stageA | run-20261202T050032Z-38d103806d | smoke: bits4 4 Stage A steps (reusing 20-question ref cache from 008d700d71) | ok | — |
| 2026-12-02 | bitwise-conf-stageA | run-20261202T050047Z-c9ec7cf647 | bits4 reference top-64 cache for the 4k Stage A train rows (ref_topk.py --bits4) | ok | — |
| 2026-12-02 | bitwise-conf-stageA | run-20261202T050054Z-1ec64e78ad | Stage A A2 exact rlcr11-pause8 seed 102 | ok | — |
| 2026-12-02 | bitwise-conf-stageA | run-20261202T050054Z-9ea96832a3 | Stage A A2 exact bits4 seed 102 (needs ref c9ec7cf647) | ok | — |
| 2026-12-02 | bitwise-conf-stageA | run-20261202T050054Z-aaf0c0a795 | Stage A A2 exact rlcr11 seed 1102 | ok | — |
| 2026-12-02 | bitwise-conf-stageA | run-20261202T050054Z-bc26f7b2df | Stage A A2 exact rlcr11-pause8 seed 1102 | ok | — |
| 2026-12-02 | bitwise-conf-stageA | run-20261202T050054Z-ba8a37fc1d | Stage A A2 exact bits4 seed 1102 (needs ref c9ec7cf647) | ok | — |
| 2026-12-02 | rlcr-prereg-B | run-20261201T051144Z-8d3c2e3263 | prereg@8760804 B0r4 sampled [requeued behind digit9; was run-20261127T113625Z-5cd7736b8a] | ok | step600 0.192 / 0.795 |
| 2026-12-03 | digit9-prereg-B | run-20261202T024229Z-47ca686e45 | digit9-stop lr probe: B2 exact s202 at 2x lr (0.00048), W 0.0054 (vs digit9 1x 0.184 / rlcr11 0.167 late dev Brier) | ok | step600 0.207 / 0.776 |
| 2026-12-03 | digit9-prereg-B | run-20261202T024229Z-ae740d1928 | digit9-stop lr probe: B2 exact s202 at 4x lr (0.00096), W 0.0054 (vs digit9 1x 0.184 / rlcr11 0.167 late dev Brier) | ok | step600 0.164 / 0.840 |
| 2026-12-04 | bitwise-conf-sweep | run-20261204T012602Z-17e97cbed6 | smoke: bits4 warm-ce + continue-from-step1000 | ok | — |
| 2026-12-04 | bitwise-conf-sweep | run-20261204T012927Z-99e0dfb8df | g0 bits4 s102 continued 1000->1600 (A2) | ok | — |
| 2026-12-04 | bitwise-conf-sweep | run-20261204T012927Z-ef710a2dd9 | g5 bits4 lr1.6e-4 F.063 warm0.1x1600 | ok | — |
| 2026-12-04 | bitwise-conf-sweep | run-20261204T012927Z-9febf4f11c | g7 rlcr11 lr1.6e-4 F.063 warm0.1x1600 (control) | ok | — |
| 2026-12-04 | bitwise-conf-sweep | run-20261204T012927Z-4d812c87f5 | g1 bits4 lr2.5e-4 F.063 | ok | — |
| 2026-12-04 | bitwise-conf-sweep | run-20261204T012927Z-1965cfcc5f | g6 bits4 lr2.5e-4 F.063 warm0.1x1600 | ok | — |
| 2026-12-04 | bitwise-conf-sweep | run-20261204T012927Z-9db7c68ec1 | g3 bits4 lr2.5e-4 F.02 | ok | — |
| 2026-12-04 | rlcr-replicate-ensemble | run-20261204T225229Z-1ff9997ed8 | SMOKE ens_run weights (8 q, B2 exact r0/r1) | ok | — |
| 2026-12-04 | rlcr-replicate-ensemble | run-20261204T225229Z-bd037566f5 | SMOKE ens_run readout (8 q, B2 exact r0/r1) | ok | — |
| 2026-12-04 | rlcr-replicate-ensemble | run-20261204T225422Z-cfdf16052c | ens weights: 19 LoRA weight averages (SWA/soups) greedy dev eval | ok | — |
| 2026-12-05 | rlcr-replicate-ensemble | run-20261204T225422Z-d7443f8c3a | ens readout: 83 cross-scoring entries (exact q of student completions by teacher adapters) | ok | — |
| 2026-12-05 | rlcr-sweep-smoke | run-20261205T063203Z-c1b9875f2b | sweepq worker /cold/experiments/prune/rrenaud/sweepq-smoke | ok | — |
| 2026-12-05 | rlcr-sweep-smoke | run-20261205T063234Z-2a811f3d81 | sweepq worker /cold/experiments/prune/rrenaud/sweepq-smoke | ok | — |
| 2026-12-05 | bitwise-conf-sweep | run-20261204T012927Z-cd919b3cd9 | g2 bits4 lr4e-4 F.063 | preempted | — |
| 2026-12-05 | rlcr-sweep-smoke | run-20261205T063419Z-fd5a74b241 | sweepq worker /cold/experiments/prune/rrenaud/sweepq-smoke | ok | — |
| 2026-12-05 | rlcr-sweep-smoke | run-20261205T063857Z-2b86d6a866 | Qwen2 trainer port parity vs HF (0.5B, FA2) | ok | — |
| 2026-12-05 | rlcr-sweep-smoke | run-20261205T063857Z-91777f181b | sweepq worker /cold/experiments/prune/rrenaud/sweepq-smoke | cancelled | — |
| 2026-12-05 | rlcr-sweep-smoke | run-20261205T064541Z-1360fc39b9 | sweepq worker /cold/experiments/prune/rrenaud/sweepq-smoke | ok | — |
| 2026-12-05 | bitwise-conf-sweep | run-20261204T012928Z-f991f31eed | g4 bits4 lr4e-4 F.02 | ok | — |
| 2026-12-05 | bitwise-conf-stageB | run-20261205T191647Z-0a51220a9c | smoke: bits4 Stage B B2 exact, 2 steps + 8-question dev eval (plumbing) | ok | step2 0.314 / 0.267 |
| 2026-12-05 | bitwise-conf-stageB | run-20261205T192409Z-4f9227f666 | smoke: bits4 Stage B continuation 2 -> 4 steps from the smoke run (CONTINUE) | ok | step4 0.049 / 1.000 |
| 2026-12-06 | rlcr-calib-smoke | run-20261206T052014Z-8122c1cae7 | smoke: sampled/brier, trainer-exact/log, fork-exact/log/decimal, fork-sampled_k, eval w/ confidence targets (uncommitted working tree on 108fabf) | cancelled | — |
| 2026-12-06 | rlcr-calib-smoke | run-20261206T053832Z-d061ddd411 | smoke rerun after TraceTask fix: fork_exact (log/decimal), fork_sampled_k, eval | ok | — |
| 2026-12-06 | bitwise-conf-stageB | run-20261206T052913Z-cd72dcd7a3 | bits4 Stage B exact B2 + support floor F=0.02 (deviation), 150-step screen, dev eval @50/100/150 @1282ca6 | ok | step150 0.237 / 0.623 |
| 2026-12-06 | rlcr-rarefact | run-20261206T185018Z-09a3fc2176 | smoke: base Qwen3-8B rarefact rollouts cache (16 q each) | failed | — |
| 2026-12-06 | rlcr-rarefact | run-20261206T185233Z-e9d8effffe | smoke 2: base Qwen3-8B rarefact rollouts cache (16 q each), in-process vLLM | ok | — |
| 2026-12-06 | rlcr-rarefact | run-20261206T185441Z-171b79511f | smoke: online exact arm, 2 steps x 16q x 8, rarefact Qwen3-8B, + test gen eval (16 q) | ok | — |
| 2026-12-06 | rlcr-rarefact | run-20261206T185441Z-2d725b9d04 | base Qwen3-8B rarefact rollouts cache: dev 1000 greedy, train 64x8, flat tests greedy | ok | — |
| 2026-12-06 | rlcr-rarefact | run-20261206T190014Z-93675a72cc | online exact s0, 600 steps x 16q x 8, lr 1e-4 W 0.02, Qwen3-8B rarefact train; gen-dev /50; flat-test gen eval | ok | — |
| 2026-12-06 | rlcr-rarefact | run-20261206T191034Z-b4f9ed4153 | online sampled s0, 600 steps x 16q x 8, lr 1e-4 W 0.02, Qwen3-8B rarefact train; gen-dev /50; flat-test gen eval | ok | — |
| 2026-12-06 | rlcr-calib-smoke | run-20261206T211030Z-7bb549a047 | smoke: staleness 1 + broadcast keep_interval, sampled/exact_log/fork_exact | ok | — |
| 2026-12-07 | rlcr-calib-probe | run-20261206T224545Z-86e2c2481d | timing probe: 10 steps x batch 128 x 1024 tok, sampled/exact_log/fork_exact, staleness 1 | ok | — |
| 2026-12-06 | rlcr-digit-head-A | run-20261206T181914Z-0b99fc9254 | A2 exact s102 head lr x0.01 @bf82b5c (5 preemptions) | ok | late (600-1000) 0.174 / 0.831 vs rlcr11 A2 0.170 / 0.837; @1000 0.160 / 0.840 |
| 2026-12-07 | rlcr-calib-baselines | run-20261207T024537Z-a81ef860ee | baseline sampled: sampled k=1, brier, digit, 300 steps, staleness 1, seed default (s0) | failed | — |
| 2026-12-07 | rlcr-calib-tree | run-20261207T030224Z-3464333955 | menu-tree exact: smoke (3 steps) then 10-step probe, log/decimal | cancelled | — |
| 2026-12-07 | rlcr-calib-tree | run-20261207T060258Z-f812b7e09c | menu-tree exact, prefix-cached menu scoring: vLLM score check, smoke, 10-step probe (log/decimal) | failed | — |
| 2026-12-07 | rlcr-calib-baselines | run-20261207T060258Z-838b9624f9 | baseline sampled_log: sampled k=1, log, digit, 300 steps, staleness 1, seed default (s0); requeued behind the tree check | cancelled | — |
| 2026-12-07 | rlcr-rarefact | run-20261207T060308Z-72f8a82c86 | smoke: base rollouts, unique+think prompt (16 q each) | ok | — |
| 2026-12-07 | rlcr-calib-tree | run-20261207T060504Z-b78e1740c3 | menu-tree exact, prefix-cached menu scoring: vLLM score check, smoke, 10-step probe (log/decimal); retry after score_check prompt fix | failed | — |
| 2026-12-07 | rlcr-calib-baselines | run-20261207T060504Z-bacd6cc6b2 | baseline sampled_log: sampled k=1, log, digit, 300 steps, staleness 1, seed default (s0); requeued behind the tree check | ok | — |
| 2026-12-07 | rlcr-calib-tree | run-20261207T081136Z-03a0189c8d | tree-exact, log, digit, 300 steps (matched to the Rewarding Doubt baseline run-20261207T060504Z-bacd6cc6b2); gpu check (report), smoke, full run | cancelled | — |
| 2026-12-07 | rlcr-calib-tree | run-20261207T093724Z-eebd06e968 | tree-exact, log, digit, 300 steps (matched to Rewarding Doubt run-20261207T060504Z-bacd6cc6b2); restart with tokenizer cache + HF offline | failed | — |
| 2026-12-07 | rlcr-calib-evals | run-20261207T102553Z-a61bd2c351 | held-out hotpot calibration: tree-exact (run-20261207T093724Z-eebd06e968) vs Rewarding Doubt (run-20261207T060504Z-bacd6cc6b2), digit/log, steps 50-300 + base, 1000 q x 4 | failed | — |
| 2026-12-07 | rlcr-calib-tree | run-20261207T102601Z-547e190174 | tree validation: gpu, score, tree_exact + tree_suffix smoke/probe, decimal 2x2 arm smokes | failed | — |
| 2026-12-06 | rlcr-rocm-smoke | run-20261206T202954Z-647efe0bae | [beast] beast W7900: bf16 matmul + test suite on GPU (quick) | ok | — |
| 2026-12-06 | rlcr-rocm-smoke | run-20261206T203549Z-0fb8e81eb4 | [beast] beast W7900: 7B math ckpt bf16 load, HF generate, packed trie vs full-seq, 3 LoRA steps | failed | — |
| 2026-12-06 | rlcr-rocm-smoke | run-20261206T203834Z-ba6515d05f | [beast] beast W7900: 7B smoke retry (values device fix) | ok | — |
| 2026-12-06 | rlcr-rocm-vllm | run-20261206T210636Z-61d4da8fdd | [beast] vLLM 0.34 rocm10 on W7900: defaults baseline, 7B math ckpt 32x16 | ok | — |
| 2026-12-06 | rlcr-rocm-vllm | run-20261206T211213Z-06031eef48 | [beast] vLLM rocm sweep: seqs512, +batched16k, +ROCM_ATTN, +TunableOp | cancelled | — |
| 2026-12-06 | rlcr-rocm-vllm | run-20261206T212331Z-fe02cf0284 | [beast] experimental flash attn: SDPA kernel probe +/- AOTRITON experimental, 7B smoke w/ experimental, vLLM aiter FA backends | ok | — |
| 2026-12-06 | rlcr-rocm-smoke | run-20261206T214236Z-b220b4f47c | [beast] paired correctness: experimental AOTriton SDPA vs math, bf16 vs fp32 ref, trie logps + LoRA grads | failed | — |
| 2026-12-06 | rlcr-rocm-smoke | run-20261206T214428Z-96bb906299 | [beast] paired flash correctness retry (grad ckpt needs train mode) | ok | — |
| 2026-12-06 | rlcr-rocm-smoke | run-20261206T214922Z-7e8b1c62ad | [beast] SDPA backward relative error vs fp32 per kernel/mask (experimental AOTriton) | ok | — |
| 2026-12-06 | rlcr-rocm-smoke | run-20261206T214938Z-c876e989e6 | [beast] SDPA dq error probe under torch 2.13+rocm10 (vllm-rocm env) | ok | — |
| 2026-12-06 | rlcr-rocm-smoke | run-20261206T215345Z-4597b9628d | [beast] train-rocm env (torch 2.13+rocm10, peft): GPU suite +/- experimental SDPA, sdpa speed+grad probes, paired 7B check, 7B smoke | cancelled | — |
| 2026-12-06 | rlcr-rocm-smoke | run-20261206T215503Z-0940798d9f | [beast] train-rocm env retry with gfx110x device pkg (AOTriton images): full sanity | ok | — |
| 2026-12-06 | rlcr-rocm-continue | run-20261206T221426Z-0bc4f9cf49 | [beast] smoke: prereg A2r1 exact (3e9453e9de) continued from step 500 to 505 on Beast (train-rocm) | failed | — |
| 2026-12-06 | rlcr-rocm-continue | run-20261206T221504Z-ea42e0b611 | [beast] smoke retry: A2r1 exact continued 500->505 on Beast (logprob_spans shim) | failed | — |
| 2026-12-06 | rlcr-rocm-continue | run-20261206T221526Z-32caed077b | [beast] smoke retry 2: A2r1 exact continued 500->505 on Beast (ref-topk path remap) | ok | — |
| 2026-12-06 | rlcr-rocm-continue | run-20261206T222445Z-edac107d56 | [beast] smoke: prereg B0r1 exact (94ca2d6060) continued 300->302 on Beast (vllm-rocm, online) | failed | — |
| 2026-12-06 | rlcr-rocm-continue | run-20261206T222445Z-ebba813180 | [beast] continuation: prereg A2r1 exact (3e9453e9de) 500->600 on Beast | ok | — |
| 2026-12-06 | rlcr-rocm-continue | run-20261206T222445Z-e8200d324f | [beast] continuation: prereg A3r2 sampled (ef8e0a05f7) 500->600 on Beast | ok | — |
| 2026-12-06 | rlcr-rocm-continue | run-20261206T222506Z-55d280dc61 | [beast] smoke retry: prereg B0r1 exact 300->302 on Beast (train file copied) | failed | — |
| 2026-12-06 | rlcr-rocm-continue | run-20261206T232052Z-ff1219a06e | [beast] smoke retry 2: prereg B0r1 exact 300->302 on Beast (math-verify installed) | ok | — |
| 2026-12-07 | rlcr-rocm-continue | run-20261206T233137Z-142d65e960 | [beast] continuation: prereg B0r1 exact (94ca2d6060) 300->400 on Beast (online, vllm-rocm) | ok | — |
| 2026-12-07 | rlcr-rocm-continue | run-20261206T233138Z-d655ebf22a | [beast] continuation: prereg B0r3 sampled (2f428c325a) 300->400 on Beast (online, vllm-rocm) | ok | — |
| 2026-12-07 | rlcr-lora-ablation-B | run-20261207T035905Z-00c318bee1 | [beast] B2 exact (lr 2.4e-4 W 0.0054 s202), LoRA r8 layers 14-27, Beast | preempted | — |
| 2026-12-07 | rlcr-perf-beast | run-20261207T073755Z-4637e51191 | [beast] Stage B perf probes: TunableOp/hipBLAS GEMMs, FlexAttention trie mask, vLLM KV 2/6/12 GB, vLLM vs HF ref top-64 | ok | — |
| 2026-12-07 | rlcr-perf-beast | run-20261207T080819Z-fee73daaba | [beast] split packed attention: logps/grads vs dense + timing; vLLM rollouts adapter on vs off | ok | — |
| 2026-12-07 | rlcr-perf-beast | run-20261207T082522Z-f6cb5facfd | [beast] vLLM attention backend sweep on Stage B rollout shape (TRITON/ROCM/ROCM_SEGMENTED/FLEX), realistic + fixed 256-token batches | ok | — |
| 2026-12-07 | rlcr-lora-ablation-B | run-20261207T061926Z-c441f7404f | [beast] B2 exact (lr 2.4e-4 W 0.0054 s202), LoRA r8 layers 14-27, Beast; resumes 00c318bee1 at step 94 | ok | step600 0.189 / 0.823 |
| 2026-12-07 | rlcr-calib-tree | run-20261207T171123Z-ae93601ab2 | tree-exact + menu-entropy bonus (beta 0.05), log, digit, 300 steps, same seed/setup as Rewarding Doubt run-20261207T060504Z-bacd6cc6b2 and collapsed exact run-20261207T093724Z-eebd06e968; stall watchdog | ok | — |
| 2026-12-07 | rlcr-rarefact | run-20261207T171126Z-b7cd02f8ff | base rollouts: unique prompt, thinking off (dev 1000, train 64x8, flat tests); requeued behind prime-rl work | cancelled | — |
| 2026-12-07 | rlcr-rarefact | run-20261207T171126Z-f4555a9944 | base rollouts: unique prompt, thinking on (dev 1000, train 64x8, flat tests); requeued behind prime-rl work | ok | — |
| 2026-12-07 | rlcr-calib-evals | run-20261207T192424Z-28c904dcdb | held-out hotpot calibration: tree-exact + entropy bonus 0.05 (run-20261207T171123Z-ae93601ab2) steps 50-300, compared with Rewarding Doubt and plain exact evals from run-20261207T102553Z-a61bd2c351 | ok | — |
| 2026-12-07 | rlcr-calib-tree | run-20261207T192425Z-859ec13edc | tree-exact + adaptive menu-entropy (target 0.7 nats), log, digit, 300 steps, same seed/setup as Rewarding Doubt run-20261207T060504Z-bacd6cc6b2; stall watchdog | cancelled | — |
| 2026-12-07 | rlcr-calib-evals | run-20261207T211321Z-47af8dfbe0 | held-out hotpot calibration: tree-exact + adaptive entropy target 0.7 (run-20261207T192425Z-859ec13edc) steps 50-300, with all earlier evals | failed | — |
| 2026-12-07 | rlcr-digit-head-A | run-20261206T181914Z-67d9c4c73d | A2r1 exact s1102 head lr x0.01 @bf82b5c | ok | late (600-1000) 0.167 / 0.832 vs rlcr11 A2r1 0.167 / 0.832; @1000 0.164 / 0.843 |
| 2026-12-08 | rlcr-calib-cap | run-20261207T224236Z-98af1a539a | sampled_log_cap: digit/log, 300 steps, max_importance_ratio 5, same seed/setup as Rewarding Doubt run-20261207T060504Z-bacd6cc6b2; smoke + stall watchdog | cancelled | — |
| 2026-12-08 | rlcr-rd-port | run-20261207T225601Z-84248072eb | Rewarding Doubt TriviaQA port: 3-step GPU smokes of rd_sampled and rd_tree (1.5B) | failed | — |
| 2026-12-08 | rlcr-calib-cap | run-20261207T225602Z-0f7c0051ef | tree_log_tgt_cap: digit/log, 300 steps, max_importance_ratio 5, same seed/setup as Rewarding Doubt run-20261207T060504Z-bacd6cc6b2; smoke + stall watchdog | failed | — |
| 2026-12-08 | rlcr-rd-port | run-20261208T004334Z-c74e21cfdf | Rewarding Doubt TriviaQA port: rd_tree 3-step GPU smoke after the train-sink admission fix (0ff722c) | ok | — |
| 2026-12-08 | rlcr-calib-cap | run-20261208T004334Z-072549d6a0 | tree_log_tgt_cap: digit/log, 300 steps, max_importance_ratio 5, same seed/setup as the sampled-log baseline run-20261207T060504Z-bacd6cc6b2; rerun (first attempt read configs while ext/prime-rl was stashed) | cancelled | — |
| 2026-12-08 | rlcr-calib-evals | run-20261208T024533Z-232c4bf06e | held-out hotpot calibration: exact + target entropy 0.7 + ratio cap 5 (run-20261208T004334Z-072549d6a0) steps 50-300, with all earlier evals; diff vs sampled-log baseline | cancelled | — |
| 2026-12-08 | rlcr-rd-port | run-20261208T031948Z-a157686a5a | Qwen2.5-3B memory fit: rd_tree_lr and rd_sampled_lr at probe size (10 real-size steps, batch 128), vLLM slice 0.40 | failed | — |
| 2026-12-08 | rlcr-rd-port | run-20261208T032152Z-fc6833b5ad | Qwen2.5-3B memory fit, retry with max_model_len 4096: rd_tree_lr and rd_sampled_lr at probe size (10 real-size steps) | cancelled | — |
| 2026-12-08 | rlcr-rd-port | run-20261208T033111Z-990b953e44 | matched RD setting smoke at Qwen2.5-3B: rd_match_tree (patch objective + menu KL 0.05) and rd_match_sampled (k=4, TRL KL shaping), 10 steps of 8 questions x 1 answer, sync, T 0.6/top-p 0.9 answers, offload=full | cancelled | — |
| 2026-12-08 | rlcr-rd-port | run-20261208T033202Z-026e72fd41 | matched RD setting smoke at Qwen2.5-3B (retry: absolute ids path): rd_match_tree and rd_match_sampled, 10 steps of 8 x 1, sync | failed | — |
| 2026-12-08 | rlcr-rd-port | run-20261208T033419Z-e5ce0130f8 | matched RD setting smoke at Qwen2.5-3B (retry 2: untruncated trained tokens skip the mask check; passes): rd_match_tree, rd_match_sampled, rd_match_tree_p8 (8 optimizer steps per batch), 10 steps each | ok | — |
| 2026-12-08 | rlcr-rd-match | run-20261208T034232Z-095df33b15 | rd_match_tree_p8: Rewarding Doubt minimal_diff setting at Qwen2.5-3B (1,024 questions, 8x1 per step, 256 steps, lr 1e-5, LoRA alpha 8, KL 0.05 to base, sync); smoke + stall watchdog | failed | — |
| 2026-12-08 | rlcr-rd-match | run-20261208T034232Z-b6673ac745 | rd_match_sampled_p8: Rewarding Doubt minimal_diff setting at Qwen2.5-3B (1,024 questions, 8x1 per step, 256 steps, lr 1e-5, LoRA alpha 8, KL 0.05 to base, sync); smoke + stall watchdog | ok | — |
| 2026-12-08 | rlcr-rd-match | run-20261208T034232Z-bd226808e0 | rd_match_tree: Rewarding Doubt minimal_diff setting at Qwen2.5-3B (1,024 questions, 8x1 per step, 256 steps, lr 1e-5, LoRA alpha 8, KL 0.05 to base, sync); smoke + stall watchdog | ok | — |
| 2026-12-08 | rlcr-rd-match | run-20261208T034232Z-8cf273352b | rd_match_sampled: Rewarding Doubt minimal_diff setting at Qwen2.5-3B (1,024 questions, 8x1 per step, 256 steps, lr 1e-5, LoRA alpha 8, KL 0.05 to base, sync); smoke + stall watchdog | ok | — |
| 2026-12-08 | rlcr-rd-match | run-20261208T041319Z-4a8cc29309 | held-out eval of the four matched RD runs (steps 100/200/256) and the 3B base: 512 patch eval questions x 4, T 0.6 top-p 0.9, 11-bin ECE | ok | — |
| 2026-12-08 | rlcr-rd-match | run-20261208T074126Z-6a08f643fb | rd_match_tree_p8_s2: matched RD setting at Qwen2.5-3B, 8 optimizer steps per batch, seed 2 (shuffled question order); smoke + stall watchdog | failed | — |
| 2026-12-08 | rlcr-rd-match | run-20261208T075526Z-cd64fb47af | rd_match_tree_p8_s3: matched exact arm, seed 3 (noise floor for the ablations) (Qwen2.5-3B, matched RD setting otherwise); smoke + stall watchdog | ok | — |
| 2026-12-08 | rlcr-rd-match | run-20261208T075526Z-052d2f0239 | abl_lr8e5: ablation of the exact arm: 1 optimizer step per batch at lr 8e-5 instead of 8 passes at 1e-5 (Qwen2.5-3B, matched RD setting otherwise); smoke + stall watchdog | ok | — |
| 2026-12-08 | rlcr-rd-match | run-20261208T075526Z-b9645e00c1 | abl_alpha32: ablation of the exact arm: default LoRA alpha 32, 1 step per batch, lr 2e-5 (Qwen2.5-3B, matched RD setting otherwise); smoke + stall watchdog | ok | — |
| 2026-12-08 | rlcr-rd-match | run-20261208T075526Z-fbe5dd16f0 | abl_t1: ablation of the exact arm: answers at T 1.0 / top-p 1.0 (Qwen2.5-3B, matched RD setting otherwise); smoke + stall watchdog | ok | — |
| 2026-12-08 | rlcr-rd-match | run-20261208T075526Z-d7a79e151d | abl_nokl: ablation of the exact arm: no KL to the base (Qwen2.5-3B, matched RD setting otherwise); smoke + stall watchdog | ok | — |
| 2026-12-08 | rlcr-rd-match | run-20261208T075527Z-669faaae9e | abl_async: ablation of the exact arm: async, staleness 1 (Qwen2.5-3B, matched RD setting otherwise); smoke + stall watchdog | ok | — |
| 2026-12-08 | rlcr-lora-ablation-B | run-20261207T062423Z-bc350490fe | [beast] B2 exact (W 0.0054 s202) at lr 1.2e-4 (half B2: 2x layers), LoRA r4 all layers 0-27, Beast | ok | step600 0.162 / 0.836 |
| 2026-12-08 | rlcr-rd-match | run-20261208T075735Z-b50d21f48d | abl_notree: ablation of the exact arm: no menu tree, no custom loss (fork mode exact: 11 branch samples per answer, mu-weighted credit, KL in the rewards, stock IPO); 8 passes, matched RD setting otherwise; smoke + stall watchdog | ok | — |
| 2026-12-08 | rlcr-rd-match | run-20261208T083155Z-cc37a46bfc | rd_match_sampled_p8 rerun with the prefix-cache salt fix (088d7b8): the first run's confidences were sampled under partly stale KV | ok | — |
| 2026-12-08 | rlcr-rd-match | run-20261208T083155Z-0916a0e49f | held-out eval (step 256) of exact seeds 2-3, six ablations and the salted sampled rerun, with the earlier evals: 512 patch eval questions x 4, RD protocol | ok | — |
| 2026-12-08 | rlcr-rd-match | run-20261208T172149Z-77cd45525e | rd_match_sampled_p8_s2: sampled arm (k=4, TRL KL), 8 steps per batch, seed 2 (shuffled order), with the prefix-cache salt fix; smoke + stall watchdog | ok | — |
| 2026-12-08 | rlcr-perf-beast | run-20261208T194937Z-5198475dd8 | [beast] gradient checkpointing on vs off (layers 21+ / 14+) for the Stage B training fwd+bwd: s per group, peak GB, grad match | ok | — |
| 2026-12-08 | rlcr-rd-match | run-20261208T172149Z-2f9e6d3475 | rd_match_sampled_p8_s3: sampled arm (k=4, TRL KL), 8 steps per batch, seed 3 (shuffled order), with the prefix-cache salt fix; smoke + stall watchdog | ok | — |
| 2026-12-08 | rlcr-rd-match | run-20261208T172149Z-af814e8165 | held-out eval (step 256) of salted sampled seeds 2-3: 512 patch eval questions x 4, RD protocol | ok | — |
| 2026-12-08 | rlcr-digit-head-A | run-20261206T181915Z-864ea1444f | A2 exact s102 head lr x0.1 @bf82b5c | ok | late (600-1000) 0.174 / 0.833 vs rlcr11 A2 0.170 / 0.837; @1000 0.154 / 0.848. Digit head closed negative: failed_experiments/digit_head_stageA |
| 2026-12-09 | bitwise-conf-stageB | run-20261206T184520Z-027c7e6bc6 | bits4 Stage B exact B2 + F=0.02, continue 150->400, dev eval every 50; abort if fresh AUROC (mean steps 280-300) < .70 @ab40203 | ok | step400 0.182 / 0.792 |
| 2026-12-09 | rlcr-rd-match | run-20261209T093304Z-07d49c83d0 | rd_k1: sampled k=1 (one confidence per answer, running-mean baseline, TRL KL), 8 passes, matched RD setting, Qwen2.5-3B; compute-matched baseline for the exact arm; smoke + stall watchdog | failed | — |
| 2026-12-09 | rlcr-rd-match | run-20261209T093305Z-7e84881ac4 | rd_k1_s2: sampled k=1 (one confidence per answer, running-mean baseline, TRL KL), 8 passes, matched RD setting, Qwen2.5-3B; compute-matched baseline for the exact arm; smoke + stall watchdog | failed | — |
| 2026-12-09 | rlcr-rd-match | run-20261209T093305Z-7c4b4e47be | rd_k1_s3: sampled k=1 (one confidence per answer, running-mean baseline, TRL KL), 8 passes, matched RD setting, Qwen2.5-3B; compute-matched baseline for the exact arm; smoke + stall watchdog | failed | — |
| 2026-12-09 | rlcr-rd-match | run-20261209T093531Z-62f9b012e1 | rd_k1 (retry): sampled k=1 (one confidence per answer, running-mean baseline, TRL KL), 8 passes, matched RD setting, Qwen2.5-3B; compute-matched baseline for the exact arm; smoke + stall watchdog; launcher now waits for vLLM KV sizing before the trainer | failed | — |
| 2026-12-09 | rlcr-rd-match | run-20261209T093659Z-32fb4a7bd6 | rd_k1_s2 (retry): sampled k=1 (one confidence per answer, running-mean baseline, TRL KL), 8 passes, matched RD setting, Qwen2.5-3B; compute-matched baseline for the exact arm; smoke + stall watchdog; launcher now waits for vLLM KV sizing before the trainer | ok | — |
| 2026-12-09 | rlcr-rd-match | run-20261209T094042Z-a6aef54191 | rd_k1 (retry): sampled k=1 (one confidence per answer, running-mean baseline, TRL KL), 8 passes, matched RD setting, Qwen2.5-3B; compute-matched baseline for the exact arm; smoke + stall watchdog; colocated launch now loads the trainer before vLLM | ok | — |
| 2026-12-09 | rlcr-lora-ablation-B | run-20261208T191122Z-d59ccd7280 | [beast] B2 exact (W 0.0054 s202) at lr 1.2e-4 (half B2: alpha=r gives r8 2x the step), LoRA r8 layers 14-27, Beast | ok | step600 0.167 / 0.821 |
| 2026-12-09 | rlcr-rd-match | run-20261209T094042Z-ea3d9d1a4d | rd_k1_s3 (retry): sampled k=1 (one confidence per answer, running-mean baseline, TRL KL), 8 passes, matched RD setting, Qwen2.5-3B; compute-matched baseline for the exact arm; smoke + stall watchdog; colocated launch now loads the trainer before vLLM | ok | — |
| 2026-12-09 | rlcr-rd-match | run-20261209T094043Z-147640353d | held-out eval (step 256) of sampled k=1 seeds 1-3: 512 patch eval questions x 4, RD protocol | ok | — |
| 2026-12-09 | rlcr-rarefact | run-20261209T060539Z-084b3f0ba2 | base rollouts: unique prompt, thinking off (dev 1000, train 64x8, flat tests); resubmit after host OOM kill | ok | — |
| 2026-12-09 | rlcr-lora-ablation-B | run-20261209T130503Z-7945aa875d | [beast] B2 exact (W 0.0054 s202) at lr 1.5e-5 (r8 lr 1.2e-4 / 8: alpha=r gives r64 8x the r8 step), LoRA r64 layers 14-27, Beast | cancelled | — |
| 2026-12-09 | rlcr11-stageA-bits4best | run-20261209T060540Z-1548a6984a | rlcr11 Stage A at bits4-best lr2.5e-4 F.02 s102 (1600 steps) | ok | — |
| 2026-12-09 | rlcr11-stageA-bits4best | run-20261209T060542Z-bcbf7d6d73 | rlcr11 Stage A at bits4-best lr2.5e-4 F.02 s1102 (1600 steps) | ok | — |
| 2026-12-10 | rlcr-stageab-3b | run-20261210T062211Z-a660b79598 | smoke: Stage A/B start eval script, 4 dev questions, 3B-Instruct, GEN + TABC_LONG prompts | ok | — |
| 2026-12-10 | rlcr-stageab-3b | run-20261210T062425Z-10ffcd9d6f | Stage A/B start: Qwen2.5-3B base vs Instruct under RLCR GEN and TABC_LONG prompts, rlcr-exact dev[:500], greedy, 1536 tokens | ok | — |
| 2026-12-10 | rlcr-lora-ablation-B | run-20261209T174924Z-6deb9ccec4 | [beast] B2 exact (W 0.0054 s202) at lr 4.2e-5 (r8 lr 1.2e-4 x sqrt(8/64): Adam LoRA update grows ~sqrt(r); lr/8 under-trained), LoRA r64 layers 14-27, Beast | ok | step600 0.164 / 0.839 |
| 2026-12-10 | rlcr-stageab-3b | run-20261210T063401Z-c8c4944df5 | rlvr3b: our 3B RLVR checkpoint for Stage A/B (Qwen2.5-3B base, TABC_LONG, reward 0.5 format + 0.5 EM, 16q x 8, T 0.7, 1536 tok, LoRA r32, 300 steps); smoke + stall watchdog | ok | — |
| 2026-12-10 | rlcr-stageab-3b | run-20261210T075449Z-df3539ad48 | smoke: Stage A pipeline (tree exact, confidence only, answer KL via ref_kl, unforked untrained) on Qwen2.5-3B base, 3 tiny steps | ok | — |
| 2026-12-10 | rlcr-stageab-3b | run-20261210T140700Z-42354b94cf | RLVR 3B checkpoint selection: steps 50-300 on dev[:500] greedy TABC_LONG | ok | — |
| 2026-12-10 | rlcr-stageab-3b | run-20261210T141850Z-e81e41974f | Stage A smoke on merged RLVR step 300 (ref = rlvr3b-base); measures answer tokens | ok | — |
| 2026-12-10 | rlcr-stageab-3b | run-20261210T142146Z-023ce35de5 | Stage A smoke, decimal menu, answer_kl 72 | ok | — |
| 2026-12-11 | rlcr-stageab-3b | run-20261210T142507Z-7718763663 | Stage A 3B: 1000 steps, menu tree, answer KL W 0.02, from RLVR step 300 | failed | — |
| 2026-12-11 | rlcr-rarefact | run-20261210T231323Z-0b46918952 | smoke: E0 probe eval (forced answers at thinking cuts), 8 rollouts per set, base Qwen3-8B unique+think | ok | — |
| 2026-12-11 | rlcr-rarefact | run-20261211T042721Z-d7930da3c8 | smoke 2: E0 probe eval + first-token diagnostics, 8 rollouts per set, base Qwen3-8B unique+think | ok | — |
| 2026-12-11 | rlcr-stageab-3b | run-20261211T043029Z-fcf612dea6 | Stage A smoke with support floor 0.053 | ok | — |
| 2026-12-11 | rlcr-rarefact | run-20261211T050340Z-97192b6b7d | E0 probe eval: forced answers + confidence at thinking cuts, base Qwen3-8B unique+think, dev + seen/heldout flat (4220 rollouts) | ok | — |
| 2026-12-11 | rlcr-stageab-3b | run-20261211T050500Z-d153516c7b | Stage A 3B: 1000 steps, menu tree + support floor 0.053, answer KL W 0.02, from RLVR step 300 | cancelled | — |
| 2026-12-11 | rlcr-stageab-3b | run-20261211T084413Z-e07493f323 | Stage A (floor) checkpoints 100-700 on dev[:500], greedy | ok | — |
| 2026-12-11 | rlcr-stageab-3b | run-20261211T085650Z-b4d5b707b7 | Stage A (floor) step 600 on test 500, greedy | ok | — |
| 2026-12-11 | rlcr-stageab-3b | run-20261211T085650Z-fedf8dac30 | Stage A diagnostic: no answer KL, 300 steps (KL-noise hypothesis) | ok | — |
| 2026-12-11 | rlcr-stageab-3b | run-20261211T101712Z-b6e7cf769c | Stage A no-KL diagnostic: dev[:500] eval of steps 100/200/300 | ok | — |
| 2026-12-11 | rlcr-stageab-3b | run-20261211T102408Z-50fbf35119 | Stage B smoke: exact (floor 0, seed1 shuffle) and k=1, 3 tiny steps | ok | — |
| 2026-12-11 | rlcr-stageab-3b | run-20261211T102825Z-2e2aea8426 | Stage B stage_b_exact, 300 steps (exact vs RLCR k=1) | cancelled | — |
| 2026-12-11 | rlcr-lora-ablation-B | run-20261211T011956Z-ea42ced708 | [beast] B2 exact (lr 2.4e-4 W 0.0054 s202) baseline r4 layers 14-27 on Beast: same-host reference for the LoRA ablations (Prune run 924698fd06) | ok | step600 0.163 / 0.842 |
| 2026-12-11 | rlcr-stageab-3b | run-20261211T102825Z-780d7e3746 | Stage B stage_b_k1, 300 steps (exact vs RLCR k=1) | failed | — |
| 2026-12-11 | rlcr-stageab-3b | run-20261211T134722Z-2bc95e47a2 | Stage B stage_b_exactf, 300 steps (exact + floor 0.053 vs RLCR k=1), ~70 s/step | ok | — |
| 2026-12-12 | rlcr-stageab-3b | run-20261211T134722Z-4f8cd2a210 | Stage B stage_b_exactf_s1, 300 steps (exact + floor 0.053 vs RLCR k=1), ~70 s/step | ok | — |
| 2026-12-12 | rlcr-lora-ablation-B | run-20261211T011956Z-cb1f46b08c | [beast] B2r2 exact (W 0.0054, seed 2202) at lr 4.2e-5, LoRA r64 layers 14-27, Beast: second seed of r64 (6deb9ccec4); pairs with Prune B2r2 6b0292e176 | ok | step600 0.159 / 0.845 |
| 2026-12-12 | rlcr-stageab-3b | run-20261211T134723Z-873fd56b37 | Stage B stage_b_k1_s1, 300 steps (exact + floor 0.053 vs RLCR k=1), ~70 s/step | ok | — |
| 2026-12-12 | rlcr-stageab-3b | run-20261211T161650Z-2b1b807864 | Stage B k1 seed 0: dev[:500] eval of steps 100/200 | ok | — |
| 2026-12-12 | rlcr-rarefact | run-20261212T071335Z-c16bc4f55d | thinking train cache for Stage A (A0 vs A1): unique+think prompt, 2000 train questions x 8 at T 0.7, base Qwen3-8B | ok | — |
| 2026-12-12 | rlcr-rarefact | run-20261212T073953Z-83032f0733 | probe cut-boundary check: paragraph end vs sentence end vs mid-sentence, 600 dev thinking rollouts, base Qwen3-8B | ok | — |
| 2026-12-12 | rlcr-stageab-3b | run-20261212T074841Z-94c80e5bd9 | Stage B dev[:500] evals: exact+floor s0/s1, k1 s1 at steps 100/200/300 | ok | — |
| 2026-12-12 | rlcr-rarefact | run-20261212T091502Z-3043fe668e | answer-KL reference (untrained Qwen3-8B top-64) on the thinking train cache, for Stage A A0/A1 | ok | — |
| 2026-12-12 | rlcr-rarefact | run-20261212T091739Z-e53e98cba7 | smoke: Stage A A1 (early probes) on thinking cache, 4 steps + small free-run and probe evals | ok | — |
| 2026-12-12 | rlcr-rarefact | run-20261212T094808Z-353c0c8543 | smoke 2: Stage A A1 with group splitting (part tokens 1500), 4 steps, no evals | ok | — |
| 2026-12-12 | rlcr-rarefact | run-20261212T095049Z-ad8f738439 | Stage A A0 seed 0: rarefact thinking cache, exact, 1000 steps x 4q x 8; then free-run dev/flat evals + probe eval | ok | — |
| 2026-12-12 | rlcr-rarefact | run-20261212T095049Z-0efc5c07a6 | Stage A A1 seed 0: rarefact thinking cache, exact, 1000 steps x 4q x 8, early probes 1 cut x 0.5; then free-run dev/flat evals + probe eval | ok | — |
| 2026-12-12 | rlcr-rarefact | run-20261212T172805Z-f5ddb1e27e | SMOKE Stage A G3 (level gain), 4 steps, full eval pipeline, live ref | ok | — |
| 2026-12-12 | rlcr-rarefact | run-20261212T172805Z-83448d2ca7 | SMOKE Stage A G2 (shuffled gold baseline), 4 steps, cached ref_topk, train only | ok | — |
| 2026-12-12 | rlcr-rarefact | run-20261212T174229Z-05d92ca9b5 | SMOKE on-policy gain G2 (shuffled gold baseline): 3 steps x 4q x 8, grad-var, full eval pipeline | failed | — |
| 2026-12-12 | rlcr-rarefact | run-20261212T174523Z-b57a7859cd | SMOKE on-policy gain G2 retry: 1500-token parts, 2.5GB KV (first try OOM in backward) | ok | — |
| 2026-12-12 | rlcr-rarefact | run-20261212T175331Z-fa6c7ea78a | on-policy gain G0 seed 0: rarefact thinking, 300 steps x 8q x 8, think-pg rlcr, grad-var every 10; then free-run + gold-curve evals | cancelled | — |
| 2026-12-12 | rlcr-rarefact | run-20261212T181751Z-7691505258 | SMOKE on-policy gain G1 with RLCR exact reward on the thinking (prepass for group means), 3 steps, train only | ok | — |
| 2026-12-12 | rlcr-rarefact | run-20261212T182008Z-ae191ba8bc | SMOKE on-policy gain G1, exact Stage B recipe (W 0.02, no floor) + answer-pg equivalence check at step 1, 3 steps, train only | ok | — |
| 2026-12-12 | rlcr-lora-ablation-B | run-20261212T071955Z-326b079f0f | [beast] B2 exact (lr 2.4e-4 W 0.0054 s202) r4 L14-27, matched compute: 32 questions/step x 300 steps (baseline 16 x 600); dev at steps 50..300 = baseline 100..600 | ok | step300 0.153 / 0.855 |
| 2026-12-13 | rlcr-rarefact | run-20261212T182539Z-e8dfeba9f4 | on-policy gain G0 seed 0 (exact Stage B recipe + thinking; arms differ only in baseline): 300 steps x 16q x 8, grad-var /10; then free-run + gold-curve evals | ok | — |
| 2026-12-13 | rlcr-lora-ablation-B | run-20261212T072129Z-a7aa3565fb | [beast] B2 exact (W 0.0054 s202) r2 L14-27 at lr 3.39e-4 (2.4e-4 x sqrt(2) for half the rank), matched compute 32 questions/step x 300 steps; pairs with r4 326b079f0f | ok | step300 0.176 / 0.813 |
| 2026-12-13 | rlcr-rarefact | run-20261212T182539Z-b924753e2d | on-policy gain G1 seed 0 (exact Stage B recipe + thinking; arms differ only in baseline): 300 steps x 16q x 8, grad-var /10; then free-run + gold-curve evals | ok | — |
| 2026-12-14 | rlcr-lrdecay-B | run-20261213T170449Z-fbe78b0852 | [beast] B2 exact s202 (Beast ea42ced708) continued 600->900 at lr 4.8e-5 (lr/5 decay phase, +50% steps); dev at 650..900 | failed | — |
| 2026-12-14 | rlcr-rarefact | run-20261212T182539Z-d10adacf2e | on-policy gain G2 seed 0 (exact Stage B recipe + thinking; arms differ only in baseline): 300 steps x 16q x 8, grad-var /10; then free-run + gold-curve evals | ok | — |
| 2026-12-14 | rlcr11-forced-answer | run-20261210T070216Z-b02726d22e | SMOKE forced rows + partial eval (12 steps) and ckpt partial eval | ok | — |
| 2026-12-14 | rlcr-lrdecay-B | run-20261213T170449Z-f73b2eb137 | [beast] control: B2 exact s202 (Beast ea42ced708) continued 600->900 at constant lr 2.4e-4 (pairs with the lr/5 continuation); dev at 650..900 | failed | — |
| 2026-12-14 | rlcr11-forced-answer | run-20261214T034953Z-94fe5fdd40 | SMOKE partial eval v2 on one ckpt | ok | — |
| 2026-12-14 | rlcr11-forced-answer | run-20261214T034953Z-ec1d14b203 | partial eval of rlcr11 lr2.5e-4 F.02 control ckpts (s102/s1102 x step1000/1600) | ok | — |
| 2026-12-14 | rlcr11-forced-answer | run-20261214T034953Z-954ae787eb | rlcr11 Stage A forced-answer rows w1 lr2.5e-4 F.02 s102 (1600 steps) | ok | — |
| 2026-12-14 | rlcr11-forced-answer | run-20261214T034953Z-df26412f7d | rlcr11 Stage A forced-answer rows w1 lr2.5e-4 F.02 s1102 (1600 steps) | ok | — |
| 2026-12-14 | rlcr-rd-ppo | run-20261214T174350Z-69f5b9792f | prime-rl PPO+value head port (Rewarding Doubt baseline): smoke, 3 tiny steps | failed | — |
| 2026-12-14 | rlcr-rd-ppo | run-20261214T174536Z-ca8b20ed5d | prime-rl PPO+value head port: smoke retry (warmup fix) | failed | — |
| 2026-12-14 | rd-trl-baseline | run-20261214T174656Z-15037d22f4 | RD released PPO (TRL 0.8.6) smoke: Qwen2.5-3B, 16 q x 2 epochs, 16-q eval | ok | — |
| 2026-12-14 | rlcr-rd-ppo | run-20261214T174743Z-b714f2d0a2 | prime-rl PPO port: smoke with CUDA_LAUNCH_BLOCKING + NCCL debug (diagnose NCCL abort) | failed | — |
| 2026-12-14 | rd-trl-baseline | run-20261214T175104Z-cb0aa63a6f | RD released PPO (TRL 0.8.6 + value head), Qwen2.5-3B, 1024 q x 2 epochs (256 steps) + released eval on 512, seed 1 | ok | — |
| 2026-12-14 | rlcr-rd-ppo | run-20261214T175356Z-30a0b5e96a | prime-rl PPO port: smoke (record pass as warmup: zero-loss backward) | failed | — |
| 2026-12-14 | rd-trl-baseline | run-20261214T184245Z-711e238a4a | RD released PPO (TRL 0.8.6 + value head), Qwen2.5-3B, 1024 q x 2 epochs (256 steps) + released eval on 512, seed 2 | ok | — |
| 2026-12-14 | rd-trl-baseline | run-20261214T184248Z-38f1893745 | RD released PPO (TRL 0.8.6 + value head), Qwen2.5-3B, 1024 q x 2 epochs (256 steps) + released eval on 512, seed 3 | ok | — |
| 2026-12-14 | rlcr-rd-ppo | run-20261214T184615Z-288bf1b97f | prime-rl PPO port: smoke (targets from the first pass, no extra pass) | failed | — |
| 2026-12-14 | rlcr-rd-ppo | run-20261214T202315Z-1d06f28904 | prime-rl PPO port: smoke (clean_exit decorator fixed) | ok | — |
| 2026-12-14 | rlcr-rd-ppo | run-20261214T202623Z-6b5dd02ab7 | prime-rl PPO port: smoke (last-pass ratio logging) | ok | — |
| 2026-12-14 | rlcr-stage-D | run-20261213T171142Z-f01ccce2c0 | [beast] Stage D: B2 exact (lr 2.4e-4 W 0.0054 s202) r4 L14-27, 16 q x 8 x 600 on the 20k fresh pool (one pass, 0.48 of pool); pairs with Stage B ea42ced708 | ok | step600 0.167 / 0.830 |
| 2026-12-14 | rlcr-rd-match | run-20261214T203002Z-d0b7c764a8 | rd_ppo: PPO + value head (TRL 0.8.6 PPOTrainer ported to prime-rl, Rewarding Doubt released baseline), 8 passes, matched RD setting, Qwen2.5-3B; smoke + stall watchdog | ok | — |
| 2026-12-14 | rlcr-rd-match | run-20261214T203002Z-e747370b11 | rd_ppo_s2: PPO + value head (TRL 0.8.6 PPOTrainer ported to prime-rl, Rewarding Doubt released baseline), 8 passes, matched RD setting, Qwen2.5-3B; smoke + stall watchdog | ok | — |
| 2026-12-14 | rlcr-rd-match | run-20261214T203002Z-8f5be15f6f | rd_ppo_s3: PPO + value head (TRL 0.8.6 PPOTrainer ported to prime-rl, Rewarding Doubt released baseline), 8 passes, matched RD setting, Qwen2.5-3B; smoke + stall watchdog | ok | — |
| 2026-12-14 | rlcr-rd-match | run-20261214T203002Z-6dafa04cd7 | held-out eval (step 256) of prime-rl PPO port seeds 1-3: 512 patch eval questions x 4, RD protocol | ok | — |
| 2026-12-15 | rlcr-rd-ppo | run-20261215T103542Z-697ec5eb13 | prime-rl PPO port, TRL-matched (minibatch order 4x2, no dropout, confidence T0.7 rep 1.05): smoke | failed | — |
| 2026-12-15 | rlcr-rarefact | run-20261215T103544Z-53a1d28573 | elbow smoke: G0 continue from step300 + fixed200 questions + tq evals | ok | — |
| 2026-12-15 | rlcr-stage-D | run-20261213T171143Z-b89b8ba787 | [beast] Stage D: B2 exact (lr 2.4e-4 W 0.0054 s202) r4 L14-27, 32 q x 4 rollouts x 600 on the 20k fresh pool (one pass, 0.96 of pool); pairs with D 16x8 | ok | step600 0.173 / 0.835 |
| 2026-12-16 | rlcr-rarefact | run-20261215T151125Z-bb321e24b3 | elbow: G0 continued from step300 to 600 (seed 1, fresh questions) | ok | — |
| 2026-12-16 | rlcr-lrdecay-B | run-20261216T021604Z-0f39453a67 | [beast] dev eval (rerun: RLCR_DATA was unset) of the lr/5 continuation fbe78b0852 and constant-lr control f73b2eb137, steps 650..900 | ok | — |
| 2026-12-16 | rlcr-rarefact | run-20261215T151241Z-8c0c69ca70 | elbow: G0 on 200 fixed questions, 200 steps (~16 epochs), dev every 25 | preempted | — |
| 2026-12-16 | rlcr-rd-ppo | run-20261215T151242Z-59d3cb672e | prime-rl PPO port, TRL-matched + RD leading pads: smoke (retry: answer rep penalty dropped) | ok | — |
| 2026-12-16 | rlcr-rd-match | run-20261216T092408Z-c63d8f1465 | rd_ppo_trl: PPO port matched to TRL 0.8.6 step (minibatches 4x2, minibatch ratio skip, no dropout, RD samplers, RD leading pads), Qwen2.5-3B; smoke + stall watchdog | ok | — |
| 2026-12-16 | rlcr-rd-match | run-20261216T092408Z-8a9029ce73 | rd_ppo_trl_s2: PPO port matched to TRL 0.8.6 step (minibatches 4x2, minibatch ratio skip, no dropout, RD samplers, RD leading pads), Qwen2.5-3B; smoke + stall watchdog | ok | — |
| 2026-12-16 | rlcr-rd-match | run-20261216T092408Z-17ca0b48bd | rd_ppo_trl_s3: PPO port matched to TRL 0.8.6 step (minibatches 4x2, minibatch ratio skip, no dropout, RD samplers, RD leading pads), Qwen2.5-3B; smoke + stall watchdog | ok | — |
| 2026-12-16 | rlcr-rd-match | run-20261216T114841Z-ffb4166b5d | held-out eval (step 256) of rd_ppo_trl seeds 1-3 (PPO port matched to TRL step + RD pads): 512 patch eval questions x 4, RD protocol | ok | — |
| 2026-12-17 | rlcr-rd-match | run-20261217T000849Z-1301e5cef9 | TRL baseline adapters (3 seeds, step 256) under the port's eval: on the dequantized 4-bit base they trained against and on bf16 Qwen2.5-3B-Instruct | failed | — |
| 2026-12-17 | rlcr-rd-match | run-20261217T001507Z-45d75876e9 | TRL baseline adapters under the port's eval, on the dequantized 4-bit base they trained against (retry, dequant fix) | ok | — |
| 2026-12-17 | rlcr-rd-match | run-20261217T232124Z-60cf983af7 | dequantize RD 4-bit training base to bf16 for the port | ok | — |
| 2026-12-17 | rlcr-rd-match | run-20261217T232147Z-c54850058e | rd_ppo_trl on RD's dequantized 4-bit base (base_q4): does the one-in-three collapse go away? smoke + stall watchdog | cancelled | — |
| 2026-12-18 | rlcr-rd-match | run-20261217T233152Z-4b3e691498 | rd_ppo_trl on RD's dequantized 4-bit base (base_q4): does the one-in-three collapse go away? smoke + stall watchdog (requeued) | ok | — |
| 2026-12-18 | rlcr-rd-match | run-20261217T233152Z-531d1e9aa3 | rd_ppo_trl_s2 on RD's dequantized 4-bit base (base_q4): does the one-in-three collapse go away? smoke + stall watchdog (requeued) | ok | — |
| 2026-12-18 | rlcr-rd-match | run-20261217T233152Z-791d80c2f7 | rd_ppo_trl_s3 on RD's dequantized 4-bit base (base_q4): does the one-in-three collapse go away? smoke + stall watchdog (requeued) | ok | — |
| 2026-12-19 | rlcr-rd-match | run-20261219T070628Z-aaf3ac7b9b | held-out eval (step 256) of rd_ppo_trl seeds 1-3 trained on RD's dequantized 4-bit base, scored on that base | ok | — |
| 2026-12-19 | prime-rl-rocm | run-20261219T065506Z-b0d4a1912c | [beast] ROCm venv probe: torch, FA2 varlen fwd/bwd (CK+triton), vLLM 0.5B generate | failed | — |
| 2026-12-19 | prime-rl-rocm | run-20261219T065627Z-7e6ecc97b2 | [beast] smoke_all.sh on W7900 (ROCm venv): sampled, trainer-exact log, fork-exact decimal, fork-sampled_k, eval | failed | — |
