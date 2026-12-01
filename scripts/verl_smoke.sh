#!/bin/bash
# gpuq payload: short verl GRPO run with verl_digit_confidence (exact single-digit confidence), Qwen2.5-0.5B-Instruct (full fine-tune by default)
# on HotpotQA, one GPU. Writes $GPUQ_RUN_DIR/{data,ckpt,train.log}.
# usage: verl_smoke.sh [STEPS] [MODEL]
set -o pipefail
steps=${1:-10} model=${2:-Qwen/Qwen2.5-0.5B-Instruct}
# LORA=0 (default): full fine-tune. verl 0.9 + vLLM 0.31 LoRA sync hands vLLM an empty adapter (StopIteration in add_lora) and hangs
lora=${LORA:-0}
out=${GPUQ_RUN_DIR:?}
ex=/home/rrenaud/rlcr-exact/trie-minimization/portable/examples
export HF_HOME=/home/rrenaud/.cache/huggingface HF_HUB_CACHE=/scratch/hf/hub HF_DATASETS_CACHE=/home/rrenaud/.cache/huggingface/datasets HF_HUB_OFFLINE=1
export PYTHONPATH=/home/rrenaud/rlcr-exact/trie-minimization/portable VERL_USE_EXTERNAL_MODULES=verl_digit_confidence
export DIGIT_CONF_COEF=1.0 DIGIT_CONF_Y_KEY=acc RAY_TMPDIR=/tmp/claude-1002/ray TMPDIR=/tmp/claude-1002
mkdir -p $RAY_TMPDIR
py=/home/rrenaud/envs/verl/bin/python
$py $ex/verl_hotpot_data.py $out/data 256 32
# a crashed Ray job can hang holding the GPU (2026-11-03: 5.5 h idle), so cap it
timeout -k 60 ${TIMEOUT:-25m} $py -m verl.trainer.main_ppo \
  algorithm.adv_estimator=grpo algorithm.norm_adv_by_std_in_grpo=False algorithm.use_kl_in_reward=False \
  data.train_files=$out/data/train.parquet data.val_files=$out/data/val.parquet \
  data.train_batch_size=4 data.max_prompt_length=2560 data.max_response_length=768 \
  data.filter_overlong_prompts=True data.truncation=error \
  actor_rollout_ref.model.path=$model actor_rollout_ref.model.use_remove_padding=False +actor_rollout_ref.model.override_config.attn_implementation=sdpa \
  actor_rollout_ref.model.lora_rank=$lora actor_rollout_ref.model.lora_alpha=$((2*lora)) actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
  actor_rollout_ref.model.enable_gradient_checkpointing=True \
  actor_rollout_ref.actor.optim.lr=${LR:-1e-6} actor_rollout_ref.actor.ppo_mini_batch_size=4 \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 actor_rollout_ref.actor.use_kl_loss=False \
  actor_rollout_ref.actor.entropy_coeff=0 \
  actor_rollout_ref.rollout.name=vllm actor_rollout_ref.rollout.n=8 actor_rollout_ref.rollout.temperature=1.0 \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.4 actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.rollout.load_format=safetensors \
  reward.custom_reward_function.path=$ex/verl_hotpot_reward.py reward.custom_reward_function.name=compute_score \
  trainer.use_v1=${USE_V1:-False} trainer.n_gpus_per_node=1 trainer.nnodes=1 trainer.total_training_steps=$steps trainer.logger='["console"]' \
  trainer.val_before_train=False trainer.test_freq=-1 trainer.save_freq=-1 \
  trainer.project_name=digit_conf trainer.experiment_name=verl_smoke trainer.default_local_dir=$out/ckpt \
  2>&1 | tee $out/train.log
