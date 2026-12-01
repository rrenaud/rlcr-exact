"""Exact single-digit confidence for verl (written against verl 0.9, FSDP engine). Needs digit_confidence.py.

verl has no hook for logits at chosen positions, so this module patches three places when imported. Import it in
every Ray process by launching with VERL_USE_EXTERNAL_MODULES=verl_digit_confidence (verl imports those modules in
`verl/__init__`), with this directory on PYTHONPATH. Settings come from the environment:

  DIGIT_CONF_COEF   weight of the confidence reward and loss (default 1.0)
  DIGIT_CONF_Y_KEY  reward_extra_info key holding correctness y in {0, 1} (default "acc": the custom reward
                    function returns {"score": ..., "acc": y})
  DIGIT_CONF_TAG    the tag before the digit (default "<confidence>")

The patches:
  1. FSDP engine, prepare_model_outputs: at each sample's digit position (micro-batch key "digit_index", the index
     of the digit token in the sample's unpadded prompt+response), three per-token outputs: the digit mass
     M = sum_d p(d), m1 = sum_d p(d) v_d and m2 = sum_d p(d) v_d^2 (zero elsewhere, differentiable). They travel like
     entropy. For y in [0, 1] the expected Brier reward is sum_d p(d) (1 - (y - v_d)^2) = M (1 - y^2) + 2 y m1 - m2.
  2. Trainer (the legacy RayPPOTrainer, trainer.use_v1=False, and the v1 PPOTrainer): the old-policy pass (_compute_old_log_prob) first marks each sample's digit, then keeps the three
     outputs; compute_advantage first adds coef * E[B] to the outcome reward (at the last response token), and after
     it drops the digit and what follows it from response_mask (the policy-gradient loss).
  3. Actor loss (ppo_loss): plus coef * the mean over samples of -E[B] from the training forward.

The sampled (RLCR k = 1) baseline needs none of this: score the sampled digit in the reward function.
"""
import os

import torch

import digit_confidence as dc

COEF = float(os.environ.get("DIGIT_CONF_COEF", "1.0"))
Y_KEY = os.environ.get("DIGIT_CONF_Y_KEY", "acc")
TAG = os.environ.get("DIGIT_CONF_TAG", "<confidence>")
OUTPUTS = ("digit_m0", "digit_m1", "digit_m2")
_DIGIT_IDS: list[int] = []


def _moments(logits_rows: torch.Tensor, digit_ids: list[int]) -> torch.Tensor:
    """[n, 3] (M, m1, m2) of the digit distribution from [n, V] tempered logits."""
    p = dc.digit_probs(logits_rows, digit_ids)
    v = dc.LEVELS.to(p.device)
    return torch.stack([p.sum(-1), p @ v, p @ v ** 2], -1)


def expected_brier_from_moments(m: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    y = y.to(m.dtype)
    return m[..., 0] * (1 - y ** 2) + 2 * y * m[..., 1] - m[..., 2]


# 1. Engine ----------------------------------------------------------------------------------------------------------

def _patch_engine():
    from verl.utils import tensordict_utils as tu
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead

    original = FSDPEngineWithLMHead.prepare_model_outputs
    if getattr(original, "_digit_patched", False):
        return

    def prepare_model_outputs(self, output, output_args, micro_batch, logits_processor_func):
        model_output = original(self, output, output_args, micro_batch, logits_processor_func)
        if "digit_index" not in micro_batch.keys():
            return model_output
        if getattr(output, "logits", None) is None:
            raise NotImplementedError("digit confidence needs logits: set use_fused_kernels=False")
        if getattr(self, "ulysses_sequence_parallel_size", 1) > 1:
            raise NotImplementedError("digit confidence: Ulysses sequence parallelism is not supported")
        ids = tu.get_non_tensor_data(data=micro_batch, key="digit_token_ids", default=None)
        if ids is not None:
            _DIGIT_IDS[:] = [int(t) for t in ids]  # kept for passes whose metadata does not carry them
        assert _DIGIT_IDS, "digit_token_ids missing from the batch metadata"
        digit_ids = list(_DIGIT_IDS)
        cu = micro_batch["input_ids"].offsets()
        index = micro_batch["digit_index"].to(cu.device)
        has = index >= 0
        nnz = int(cu[-1])
        if tu.get_non_tensor_data(data=micro_batch, key="use_remove_padding", default=True):
            flat = output.logits.squeeze(0)  # (total_nnz [+ pad], V); row k predicts token k + 1
            rows = cu[:-1][has] + index[has] - 1
            temp = output_args["temperature_rmpad"][rows]
            logits_rows = flat[rows] / temp.clamp(min=1e-8).unsqueeze(-1).to(flat.dtype)
        else:
            b = torch.nonzero(has).squeeze(-1)
            temp = output_args["temperature"][b]
            logits_rows = output.logits[b, index[has] - 1] / temp.clamp(min=1e-8).unsqueeze(-1).to(output.logits.dtype)
            rows = cu[:-1][has] + index[has] - 1
        m = _moments(logits_rows, digit_ids)
        for k, name in enumerate(OUTPUTS):
            vec = m.new_zeros(nnz).index_put((rows,), m[:, k])
            model_output[name] = torch.nested.nested_tensor_from_jagged(vec, cu)
        return model_output

    prepare_model_outputs._digit_patched = True
    FSDPEngineWithLMHead.prepare_model_outputs = prepare_model_outputs


# 2. Trainer ---------------------------------------------------------------------------------------------------------

def _patch_trainer():
    from verl.trainer.ppo import ray_trainer
    from verl.utils import tensordict_utils as tu
    from verl.workers.utils.padding import left_right_2_no_padding, no_padding_2_padding

    cls = ray_trainer.RayPPOTrainer
    if getattr(cls._compute_old_log_prob, "_digit_patched", False):
        return
    original_old = cls._compute_old_log_prob
    original_adv = ray_trainer.compute_advantage
    original_update = cls._update_actor

    def mark_digits(self, batch):
        """digit_pos (response-relative, -1: none) and digit_index (in the unpadded prompt+response) per sample."""
        if "digit_index" in batch.batch.keys():
            return
        if not hasattr(self, "_digit_ids"):
            self._digit_ids, self._decode_cache = dc.digit_token_ids(self.tokenizer), {}
        responses, rmask = batch.batch["responses"], batch.batch["response_mask"]
        R = responses.shape[1]
        prompt_len = batch.batch["attention_mask"][:, :-R].sum(-1)
        pos = [dc.digit_position(r[m.bool()].tolist(), self.tokenizer, TAG, self._decode_cache)
               for r, m in zip(responses, rmask)]
        pos_t = torch.tensor([-1 if p is None else p for p in pos])
        batch.batch["digit_pos"] = pos_t
        batch.batch["digit_index"] = torch.where(pos_t >= 0, prompt_len.cpu() + pos_t, torch.full_like(pos_t, -1))

    def _compute_old_log_prob(self, batch):
        """verl's own pass (as in 0.9), keeping the digit moments as well."""
        mark_digits(self, batch)
        batch_td = left_right_2_no_padding(batch.to_tensordict())
        tu.assign_non_tensor(batch_td, calculate_entropy=True, compute_loss=False,
                             calculate_sum_pi_squared=self.config.actor_rollout_ref.actor.get("calculate_sum_pi_squared", False),
                             digit_token_ids=tuple(self._digit_ids))  # a list would be read as per-sample data
        output = self.actor_rollout_wg.compute_log_prob(batch_td)
        old, mfu = original_old_from_output(self, output, batch_td)
        for name in OUTPUTS:
            old.batch[name] = no_padding_2_padding(tu.get(output, name), batch_td).float().sum(-1)
        return old, mfu

    def original_old_from_output(self, output, batch_td):
        # The tail of verl 0.9's _compute_old_log_prob: padded old_log_probs and entropys (+ the optional extras).
        from verl.protocol import DataProto
        result = {"old_log_probs": no_padding_2_padding(tu.get(output, "log_probs"), batch_td).float(),
                  "entropys": no_padding_2_padding(tu.get(output, "entropy"), batch_td).float()}
        routed = tu.get(output, "routed_experts")
        if routed is not None:
            result["routed_experts"] = routed
        if self.config.actor_rollout_ref.actor.get("calculate_sum_pi_squared", False):
            result["sum_pi_squared"] = no_padding_2_padding(tu.get(output, "sum_pi_squared"), batch_td).float()
        return DataProto.from_tensordict(tu.get_tensordict(result)), tu.get(output, "metrics")["mfu"]

    def compute_advantage(batch, *args, **kwargs):
        if "digit_m0" in batch.batch.keys():
            y = torch.tensor([float(v) for v in batch.non_tensor_batch[Y_KEY]])
            m = torch.stack([batch.batch[n] for n in OUTPUTS], -1).cpu()
            eb = expected_brier_from_moments(m, y)
            rewards, rmask = batch.batch["token_level_rewards"], batch.batch["response_mask"]
            last = (rmask.sum(-1) - 1).clamp(min=0).long()
            rewards[torch.arange(len(last)), last] += COEF * eb.to(rewards.device, rewards.dtype)
            batch.batch["digit_y"] = y
        batch = original_adv(batch, *args, **kwargs)
        if "digit_pos" in batch.batch.keys():
            pos = batch.batch["digit_pos"].tolist()
            batch.batch["response_mask"] = dc.mask_from(batch.batch["response_mask"], [p if p >= 0 else None for p in pos])
        return batch

    def _update_actor(self, batch):
        batch.meta_info["digit_token_ids"] = tuple(self._digit_ids)
        return original_update(self, batch)

    _compute_old_log_prob._digit_patched = True
    cls._compute_old_log_prob = _compute_old_log_prob
    cls._update_actor = _update_actor
    ray_trainer.compute_advantage = compute_advantage


# 3. Loss ------------------------------------------------------------------------------------------------------------

def _patch_loss():
    from verl.utils import tensordict_utils as tu
    from verl.utils.metric import AggregationType, Metric
    from verl.workers import engine_workers
    from verl.workers.utils import losses

    original = losses.ppo_loss
    if getattr(original, "_digit_patched", False):
        return

    def ppo_loss(config, model_output, data, dp_group=None):
        loss, metrics = original(config, model_output, data, dp_group)
        if "digit_m0" not in model_output or "digit_y" not in data.keys():
            return loss, metrics
        cu = model_output["digit_m0"].offsets()
        index = data["digit_index"].to(cu.device)
        has = index >= 0
        if has.any():
            rows = cu[:-1][has] + index[has] - 1
            m = torch.stack([model_output[n].values()[rows] for n in OUTPUTS], -1)
            eb = expected_brier_from_moments(m, data["digit_y"].to(m.device)[has])
            gbs = data["global_batch_size"]
            # Sum over this micro-batch's samples, normalised like verl's seq-mean losses over the global batch.
            conf = -eb.sum() / gbs * data["dp_size"] if gbs is not None else -eb.sum() / has.numel()
            loss = loss + COEF * conf
            metrics["digit/expected_brier"] = Metric(value=eb.mean().detach(), aggregation=AggregationType.MEAN)
            metrics["digit/mass"] = Metric(value=m[:, 0].mean().detach(), aggregation=AggregationType.MEAN)
        return loss, metrics

    ppo_loss._digit_patched = True
    losses.ppo_loss = ppo_loss
    engine_workers.ppo_loss = ppo_loss  # the name the workers bind at loss_fn construction


def _patch_trainer_v1():
    """The same two trainer hooks for verl's v1 PPOTrainer, whose batches live in TransferQueue as nested tensors."""
    try:
        import transfer_queue as tq
        from verl.trainer.ppo.v1 import trainer_base
    except ImportError:  # v1 needs the TransferQueue package
        return
    from tensordict import TensorDict
    from verl.workers.utils.padding import response_from_nested

    cls = trainer_base.PPOTrainer
    if getattr(cls._compute_old_log_prob, "_digit_patched", False):
        return
    original_old, original_adv = cls._compute_old_log_prob, cls._compute_advantage

    def get(batch, fields):
        return tq.kv_batch_get(keys=batch.keys, partition_id=batch.partition_id, select_fields=fields)

    def put(batch, fields: dict):
        n = len(next(iter(fields.values())))
        return tq.kv_batch_put(keys=batch.keys, partition_id=batch.partition_id, fields=TensorDict(fields, batch_size=n))

    def _compute_old_log_prob(self, batch, metrics):
        if not hasattr(self, "_digit_ids"):
            self._digit_ids, self._decode_cache = dc.digit_token_ids(self.tokenizer), {}
        data = get(batch, ["prompts", "responses"])
        prompt_len = data["prompts"].offsets().diff().cpu()
        pos = [dc.digit_position(r.tolist(), self.tokenizer, TAG, self._decode_cache) for r in data["responses"].unbind()]
        pos_t = torch.tensor([-1 if p is None else p for p in pos])
        put(batch, {"digit_pos": pos_t, "digit_index": torch.where(pos_t >= 0, prompt_len + pos_t, torch.full_like(pos_t, -1))})
        batch.extra_info["digit_token_ids"] = tuple(self._digit_ids)
        batch = original_old(self, batch, metrics)
        out = get(batch, [*OUTPUTS, "response_mask"])
        put(batch, {f"{n}_sum": response_from_nested(out[n], out["response_mask"]).float().sum(-1) for n in OUTPUTS})
        return batch

    def _compute_advantage(self, batch, metrics):
        data = get(batch, ["rm_scores", "extra_fields", *(f"{n}_sum" for n in OUTPUTS)])
        extra = data["extra_fields"]
        extra = extra.tolist() if hasattr(extra, "tolist") else list(extra)
        y = torch.tensor([float((e or {}).get("reward_extra_info", {}).get(Y_KEY, 0.0)) for e in extra])
        m = torch.stack([data[f"{n}_sum"] for n in OUTPUTS], -1).cpu()
        eb = expected_brier_from_moments(m, y)
        rm = data["rm_scores"]
        vals, offsets = rm.values().clone(), rm.offsets()
        vals[offsets[1:] - 1] += COEF * eb.to(vals.device, vals.dtype)  # the outcome reward sits on the last token
        put(batch, {"rm_scores": torch.nested.nested_tensor_from_jagged(vals, offsets), "digit_y": y})
        metrics["digit/expected_brier"] = eb.mean().item()
        metrics["digit/mass"] = m[:, 0].mean().item()
        batch = original_adv(self, batch, metrics)
        mk = get(batch, ["response_mask", "digit_pos"])
        mask, pos = mk["response_mask"], mk["digit_pos"].tolist()
        rows = [t.clone() for t in mask.unbind()]
        for r, p in zip(rows, pos):
            if p >= 0:
                r[p:] = 0
        put(batch, {"response_mask": torch.nested.as_nested_tensor(rows, layout=torch.jagged)})
        return batch

    _compute_old_log_prob._digit_patched = True
    cls._compute_old_log_prob = _compute_old_log_prob
    cls._compute_advantage = _compute_advantage


def _patch_tied_sync():
    """Not digit-specific: a verl 0.9 + vLLM 0.31 bug. vLLM checks each weight bucket on its own, so a bucket holding a
    tied model's lm_head.weight without model.embed_tokens.weight fails ("tied weight is uninitialized"). vLLM never
    loads the tied lm_head anyway, so leave it out of the stream."""
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngine

    original = FSDPEngine.get_per_tensor_param
    if getattr(original, "_digit_patched", False):
        return

    def get_per_tensor_param(self, *args, **kwargs):
        params, peft_config = original(self, *args, **kwargs)
        if getattr(self.model_config.hf_config, "tie_word_embeddings", False):
            params = ((n, t) for n, t in params if not n.endswith("lm_head.weight"))
        return params, peft_config

    get_per_tensor_param._digit_patched = True
    FSDPEngine.get_per_tensor_param = get_per_tensor_param


def _patch_padding_without_flash_attn():
    """Not digit-specific: verl's unpad/pad helpers import flash_attn on CUDA even when attention runs on SDPA. Without
    flash_attn, route them to verl's own pure-torch copies (written for NPUs)."""
    import importlib.util

    if importlib.util.find_spec("flash_attn") is not None:
        return
    from verl.utils import attention_utils, npu_flash_attn_utils as fallback

    def functions():
        return fallback.index_first_axis, fallback.pad_input, fallback.rearrange, fallback.unpad_input

    attention_utils._get_attention_functions = functions


def install():
    _patch_padding_without_flash_attn()
    _patch_tied_sync()
    _patch_engine()
    _patch_loss()
    _patch_trainer()
    _patch_trainer_v1()


install()
