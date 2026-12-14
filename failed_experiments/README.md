# Failed experiments

Closed experiments with negative results, kept with their write-up, data and analysis code so the question doesn't
get re-asked. One folder per experiment; each has a README with the verdict and pointers to the runs.

- [digit_head_stageA](digit_head_stageA/) — trainable lm_head digit rows next to the rlcr11 exact LoRA. Ties the
  no-head runs on 2 seeds × 2 head learning rates; the head learns a fixed bias the LoRA already makes. Closed
  2026-12-08.
- [bitwise_conf_bits4](bitwise_conf_bits4/) — confidence as 4 binary digits (bits4) and 8 pause tokens (pause8) vs
  decimal rlcr11. pause8 ties; bits4 ties after tuning but plateaus for hundreds of steps and collapses in Stage B
  without a support floor. Closed 2026-12-08.
- [forced_answer_partial](forced_answer_partial/) — Stage A rows forcing the gold or a wrong answer after truncated
  reasoning, plus a partial-reasoning dev eval. No full-rollout gain; balanced 50/50 pairs teach the model to ignore
  question difficulty without an analysis, so own-answer AUROC after partial reasoning falls from ~.79 to .31–.46.
  Closed 2026-12-14.
