"""Exact single-digit confidence for TRL's GRPOTrainer (written against trl 1.17). Needs digit_confidence.py.

    trainer = DigitConfidenceGRPOTrainer(model=..., args=GRPOConfig(...), train_dataset=...,
                                         reward_funcs=[correct_reward], correctness_func=correct_reward,
                                         conf_coef=1.0)

`correctness_func` is a TRL-style reward function returning y in {0, 1} per completion (it may also be one of the
reward_funcs). The trainer adds one reward function, the confidence reward, weighted by conf_coef:
  exact=True:   sum_d p(d) B(y, d/9), with p the policy's digit distribution at the confidence position; the digit
                token and what follows it leave the policy-gradient loss, and the loss gains
                conf_coef * confidence_loss at that position (the analytic gradient of the same expected reward);
  exact=False:  B(y, d/9) of the sampled digit (RLCR-style k = 1); only the tokens after the digit leave the loss.

p costs no extra positions. TRL's fused LM head scores chosen token ids at chosen positions (`score_ids`), so the
ten digits are scored at the one confidence position of each forward TRL already runs: the no-grad old-policy pass
(run whenever vLLM importance-sampling correction is on, or generation and optimizer steps are misaligned) for the
reward, and the training pass for the loss. When TRL skips the old-policy pass (no vLLM, aligned steps), the reward
runs one no-grad forward of its own.
"""
import torch
from trl import GRPOTrainer

import digit_confidence as dc


class DigitConfidenceGRPOTrainer(GRPOTrainer):
    def __init__(self, *args, reward_funcs, correctness_func, conf_coef: float = 1.0, exact: bool = True,
                 tag: str = "<confidence>", **kwargs):
        reward_funcs = list(reward_funcs) if isinstance(reward_funcs, (list, tuple)) else [reward_funcs]
        args_cfg = kwargs.get("args") if "args" in kwargs else (args[1] if len(args) > 1 else None)
        if args_cfg is not None and args_cfg.reward_weights is not None:
            args_cfg.reward_weights = list(args_cfg.reward_weights) + [conf_coef]
            self._conf_weight = 1.0  # carried by reward_weights
        else:
            self._conf_weight = conf_coef  # reward_weights default to 1: scale inside the function
        self.correctness_func, self.conf_coef, self.exact, self.tag = correctness_func, conf_coef, exact, tag
        self._decode_cache, self._capture, self._digit_logp = {}, False, None
        super().__init__(*args, reward_funcs=reward_funcs + [self.confidence_reward], **kwargs)
        self.digit_ids = dc.digit_token_ids(self._tokenizer)

    # Positions and scoring ------------------------------------------------------------------------------------------

    def _positions(self, completion_ids: torch.Tensor, completion_mask: torch.Tensor) -> list[int | None]:
        return [dc.digit_position(ids[m.bool()].tolist(), self._tokenizer, self.tag, self._decode_cache)
                for ids, m in zip(completion_ids, completion_mask)]

    def _get_per_token_logps_and_entropies(self, model, input_ids, attention_mask, logits_to_keep, batch_size=None,
                                           **kwargs):
        """TRL's forward, with the ten digits scored at each row's confidence position via `score_ids`; the digit
        log-probs [B, 10] (rows without a position: -inf) are left in self._last_digit_logp."""
        B, L = input_ids.shape
        pos = self._positions(input_ids[:, -logits_to_keep:], attention_mask[:, -logits_to_keep:])
        score_ids = input_ids.new_full((B, L, 10), -1)
        for b, p in enumerate(pos):
            if p is not None:
                score_ids[b, L - logits_to_keep + p] = torch.tensor(self.digit_ids, device=input_ids.device)
        chunk = batch_size or B
        state = {"start": 0, "out": []}

        def pre(module, a, kw):
            n = kw["input_ids"].shape[0]
            kw["score_ids"] = score_ids[state["start"]: state["start"] + n]
            state["start"] += n
            return a, kw

        def post(module, a, kw, out):
            state["out"].append(out.score_log_probs)

        h1 = model.register_forward_pre_hook(pre, with_kwargs=True)
        h2 = model.register_forward_hook(post, with_kwargs=True)
        try:
            result = super()._get_per_token_logps_and_entropies(model, input_ids, attention_mask, logits_to_keep,
                                                                batch_size=chunk, **kwargs)
        finally:
            h1.remove(); h2.remove()
        scores = torch.cat(state["out"])  # [B, L - 1, 10], shifted like labels: row t scores input token t + 1
        logp = scores.new_full((B, 10), float("-inf"))
        rows = [b for b, p in enumerate(pos) if p is not None]
        if rows:
            cols = [L - logits_to_keep + pos[b] - 1 for b in rows]
            logp = logp.index_put((torch.tensor(rows, device=logp.device),), scores[rows, cols])
        self._last_digit_logp = logp
        if self._capture:  # the first forward after generation: the old-policy pass
            self._digit_logp, self._capture = logp.detach(), False
        return result

    # Generation-time reward -----------------------------------------------------------------------------------------

    def _old_pass_runs(self) -> bool:
        """TRL's own condition for computing old_per_token_logps in _generate_and_score_completions."""
        generate_every = self.args.steps_per_generation * self.num_iterations
        return (self.args.gradient_accumulation_steps % generate_every != 0
                or (self.use_vllm and self.vllm_importance_sampling_correction))

    def _generate_and_score_completions(self, inputs):
        self._digit_logp, self._capture, self._batch_y = None, self._old_pass_runs(), None
        out = super()._generate_and_score_completions(inputs)
        pos = self._positions(out["completion_ids"], out["completion_mask"])
        cut = [None if p is None else (p if self.exact else p + 1) for p in pos]
        loss_mask = dc.mask_from(out.get("tool_mask", torch.ones_like(out["completion_mask"])), cut)
        out["tool_mask"] = loss_mask  # TRL multiplies completion_mask by it for the loss only
        out["num_items_in_batch"] = self.accelerator.gather((out["completion_mask"] * loss_mask).sum()).sum()
        out["digit_y"] = self._batch_y
        out["digit_pos"] = torch.tensor([-1 if p is None else p for p in pos], device=out["completion_ids"].device)
        return out

    def confidence_reward(self, prompts, completions, completion_ids, **kwargs):
        y = torch.tensor([float(v) for v in self.correctness_func(prompts=prompts, completions=completions,
                                                                completion_ids=completion_ids, **kwargs)],
                         device=self.accelerator.device)
        self._batch_y = y
        if not self.exact:
            pos = [dc.digit_position(ids, self._tokenizer, self.tag, self._decode_cache) for ids in completion_ids]
            return [self._conf_weight * dc.sampled_brier(ids, p, self.digit_ids, v)
                    for ids, p, v in zip(completion_ids, pos, y.tolist())]
        if self._digit_logp is None:  # TRL ran no old-policy pass: score the digits with one no-grad forward
            self._digit_logp = self._score_digits(prompts, completion_ids)
        p = self._digit_logp.exp()  # -inf rows (no position) give p = 0, reward 0
        return (self._conf_weight * dc.expected_brier(p, y)).tolist()

    @torch.no_grad()
    def _score_digits(self, prompts, completion_ids):
        prompt_ids = self._tokenize_prompts(prompts)[0]
        pad = self._tokenizer.pad_token_id
        P = max(len(p) for p in prompt_ids)
        C = max(len(c) for c in completion_ids)
        ids = torch.tensor([[pad] * (P - len(p)) + list(p) + list(c) + [pad] * (C - len(c))
                            for p, c in zip(prompt_ids, completion_ids)], device=self.accelerator.device)
        mask = torch.tensor([[0] * (P - len(p)) + [1] * (len(p) + len(c)) + [0] * (C - len(c))
                             for p, c in zip(prompt_ids, completion_ids)], device=self.accelerator.device)
        self._get_per_token_logps_and_entropies(self.model, ids, mask, C,
                                                batch_size=self.args.per_device_train_batch_size)
        return self._last_digit_logp.detach()

    # Training loss --------------------------------------------------------------------------------------------------

    def _compute_loss(self, model, inputs):
        loss = super()._compute_loss(model, inputs)  # its training forward leaves the digit log-probs behind
        if not self.exact:
            return loss
        has = inputs["digit_pos"] >= 0
        mode = "train" if self.model.training else "eval"
        if has.any():
            p = self._last_digit_logp[has].exp()
            conf = -dc.expected_brier(p, inputs["digit_y"][has]).sum() / has.numel()
            accumulation = self.current_gradient_accumulation_steps if mode == "train" else 1.0
            loss = loss + self.conf_coef * conf / accumulation
            self._metrics[mode]["digit/mass"].append(self.accelerator.gather(p.sum(-1).mean()).mean().item())
            ev = (p / p.sum(-1, keepdim=True).clamp_min(1e-12)) @ dc.LEVELS.to(p.device)
            self._metrics[mode]["digit/expected_conf"].append(self.accelerator.gather(ev.mean()).mean().item())
        self._metrics[mode]["digit/has_position"].append(self.accelerator.gather(has.float().mean()).mean().item())
        return loss
