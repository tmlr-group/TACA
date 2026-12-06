#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

model_path="${MODEL_PATH:-Qwen/Qwen2.5-7B-Instruct}"
data_dir="${DATA_DIR:-$PWD/data/DigitalLearningGmbH/MATH-lighteval}"
train_file="${TRAIN_FILE:-$data_dir/train.parquet}"
val_file="${VAL_FILE:-$data_dir/test.parquet}"
output_dir="${OUTPUT_DIR:-$PWD/checkpoints/taca-math-7b}"
export TOKENIZERS_PARALLELISM=false
export CUBLAS_WORKSPACE_CONFIG=:4096:8

python -m verl.trainer.main_ppo \
  algorithm.adv_estimator=taca \
  algorithm.taca.lambda_gic="${LAMBDA_GIC:-0.25}" \
  algorithm.taca.enable_anchor_replay=true algorithm.taca.anchor_coef=0.05 \
  algorithm.use_kl_in_reward=false \
  "data.train_files=$train_file" "data.val_files=$val_file" \
  data.train_batch_size=32 data.val_batch_size=256 \
  data.max_prompt_length=7168 data.max_response_length=1024 \
  data.filter_overlong_prompts=true data.truncation=right data.shuffle=true data.seed=42 \
  "actor_rollout_ref.model.path=$model_path" \
  actor_rollout_ref.model.use_remove_padding=true actor_rollout_ref.model.enable_gradient_checkpointing=true \
  actor_rollout_ref.actor.optim.lr=1e-6 actor_rollout_ref.actor.use_dynamic_bsz=false \
  actor_rollout_ref.actor.ppo_mini_batch_size=32 actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.actor.ppo_max_token_len_per_gpu=32768 actor_rollout_ref.actor.use_kl_loss=false \
  actor_rollout_ref.actor.use_invalid_action_penalty=false \
  actor_rollout_ref.actor.fsdp_config.seed=42 actor_rollout_ref.actor.fsdp_config.full_determinism=true \
  actor_rollout_ref.rollout.name=vllm actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.23 actor_rollout_ref.rollout.enable_chunked_prefill=true \
  actor_rollout_ref.rollout.max_num_batched_tokens=8192 actor_rollout_ref.rollout.enforce_eager=false \
  actor_rollout_ref.rollout.free_cache_engine=false actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=4096 \
  actor_rollout_ref.rollout.temperature=1.0 actor_rollout_ref.rollout.top_p=1.0 ++actor_rollout_ref.rollout.seed=42 \
  actor_rollout_ref.rollout.val_kwargs.n=1 actor_rollout_ref.rollout.val_kwargs.temperature=0.6 \
  actor_rollout_ref.rollout.val_kwargs.do_sample=true \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 actor_rollout_ref.ref.fsdp_config.param_offload=true \
  env.seed=42 env.max_steps=6 env.history_length=6 env.rollout.n=8 \
  env.informal_math_training.python_code_timeout=3 \
  trainer.logger='[console]' trainer.project_name=taca trainer.experiment_name=taca-math-7b \
  trainer.nnodes=1 "trainer.n_gpus_per_node=${N_GPUS:-4}" \
  trainer.save_freq=50 trainer.test_freq=50 trainer.total_epochs=10 trainer.total_training_steps=300 \
  trainer.val_before_train=false trainer.max_actor_ckpt_to_keep=1 \
  ++trainer.best_checkpoint_metric=val/macro_accuracy \
  "trainer.default_local_dir=$output_dir" "trainer.validation_data_dir=$output_dir/validation" "$@"
