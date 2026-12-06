# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright 2023-2024 SGLang Team
# Copyright 2025 ModelBest Inc. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
FSDP PPO Trainer with Ray-based single controller.
This trainer supports model-agonistic model initialization with huggingface
"""

import json
import math
import os
import shutil
import uuid
from collections import defaultdict
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, field
from enum import Enum
from pprint import pprint
from typing import Dict, Optional, Type

import numpy as np
import ray
import torch
from codetiming import Timer
from omegaconf import OmegaConf, open_dict
from torch.utils.data import Dataset, Sampler
from torchdata.stateful_dataloader import StatefulDataLoader
from tqdm import tqdm

from verl import DataProto
from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto
from verl.single_controller.base import Worker
from verl.single_controller.ray import RayClassWithInitArgs, RayResourcePool, RayWorkerGroup
from verl.single_controller.ray.base import create_colocated_worker_cls
from verl.trainer.ppo import core_algos
from verl.trainer.ppo.core_algos import agg_loss
from verl.trainer.ppo.metric_utils import (
    compute_data_metrics,
    compute_throughout_metrics,
    compute_timing_metrics,
    process_validation_metrics,
)
from verl.trainer.ppo.reward import compute_reward, compute_reward_async
from verl.utils.checkpoint.checkpoint_manager import find_latest_ckpt_path, get_checkpoint_tracker_filename
from verl.utils.metric import (
    reduce_metrics,
)
from verl.utils.seqlen_balancing import get_seqlen_balanced_partitions, log_seqlen_unbalance
from verl.utils.torch_functional import masked_mean
from verl.utils.tracking import ValidationGenerationsLogger
from verl.workers.rollout.async_server import AsyncLLMServerManager

from agent_system.multi_turn_rollout import TrajectoryCollector, adjust_batch

WorkerType = Type[Worker]


class Role(Enum):
    """
    To create more roles dynamically, you can subclass Role and add new members
    """

    Actor = 0
    Rollout = 1
    ActorRollout = 2
    Critic = 3
    RefPolicy = 4
    RewardModel = 5
    ActorRolloutRef = 6


class AdvantageEstimator(str, Enum):
    """
    Using an enumeration class to avoid spelling errors in adv_estimator
    """

    GAE = "gae"
    GRPO = "grpo"
    TACA = "taca"
    REINFORCE_PLUS_PLUS = "reinforce_plus_plus"
    REINFORCE_PLUS_PLUS_BASELINE = "reinforce_plus_plus_baseline"
    REMAX = "remax"
    RLOO = "rloo"
    GRPO_PASSK = "grpo_passk"


@dataclass
class ResourcePoolManager:
    """
    Define a resource pool specification. Resource pool will be initialized first.
    """

    resource_pool_spec: dict[str, list[int]]
    mapping: dict[Role, str]
    resource_pool_dict: dict[str, RayResourcePool] = field(default_factory=dict)

    def create_resource_pool(self):
        for resource_pool_name, process_on_nodes in self.resource_pool_spec.items():
            # max_colocate_count means the number of WorkerGroups (i.e. processes) in each RayResourcePool
            # For FSDP backend, we recommend using max_colocate_count=1 that merge all WorkerGroups into one.
            # For Megatron backend, we recommend using max_colocate_count>1
            # that can utilize different WorkerGroup for differnt models
            resource_pool = RayResourcePool(process_on_nodes=process_on_nodes, use_gpu=True, max_colocate_count=1, name_prefix=resource_pool_name)
            self.resource_pool_dict[resource_pool_name] = resource_pool

        self._check_resource_available()

    def get_resource_pool(self, role: Role) -> RayResourcePool:
        """Get the resource pool of the worker_cls"""
        return self.resource_pool_dict[self.mapping[role]]

    def get_n_gpus(self) -> int:
        """Get the number of gpus in this cluster."""
        return sum([n_gpus for process_on_nodes in self.resource_pool_spec.values() for n_gpus in process_on_nodes])

    def _check_resource_available(self):
        """Check if the resource pool can be satisfied in this ray cluster."""
        node_available_resources = ray.state.available_resources_per_node()
        node_available_gpus = {node: node_info.get("GPU", 0) if "GPU" in node_info else node_info.get("NPU", 0) for node, node_info in node_available_resources.items()}

        # check total required gpus can be satisfied
        total_available_gpus = sum(node_available_gpus.values())
        total_required_gpus = sum([n_gpus for process_on_nodes in self.resource_pool_spec.values() for n_gpus in process_on_nodes])
        if total_available_gpus < total_required_gpus:
            raise ValueError(f"Total available GPUs {total_available_gpus} is less than total desired GPUs {total_required_gpus}")

        # check each resource pool can be satisfied, O(#resource_pools * #nodes)
        for resource_pool_name, process_on_nodes in self.resource_pool_spec.items():
            num_gpus, num_nodes = process_on_nodes[0], len(process_on_nodes)
            for node, available_gpus in node_available_gpus.items():
                if available_gpus >= num_gpus:
                    node_available_gpus[node] -= num_gpus
                    num_nodes -= 1
                    if num_nodes == 0:
                        break
            if num_nodes > 0:
                raise ValueError(f"Resource pool {resource_pool_name}: {num_gpus}*{num_nodes}" + "cannot be satisfied in this ray cluster")


def apply_kl_penalty(data: DataProto, kl_ctrl: core_algos.AdaptiveKLController, kl_penalty="kl", multi_turn=False):
    """Apply KL penalty to the token-level rewards.

    This function computes the KL divergence between the reference policy and current policy,
    then applies a penalty to the token-level rewards based on this divergence.

    Args:
        data (DataProto): The data containing batched model outputs and inputs.
        kl_ctrl (core_algos.AdaptiveKLController): Controller for adaptive KL penalty.
        kl_penalty (str, optional): Type of KL penalty to apply. Defaults to "kl".
        multi_turn (bool, optional): Whether the data is from a multi-turn conversation. Defaults to False.

    Returns:
        tuple: A tuple containing:
            - The updated data with token-level rewards adjusted by KL penalty
            - A dictionary of metrics related to the KL penalty
    """
    responses = data.batch["responses"]
    response_length = responses.size(1)
    token_level_scores = data.batch["token_level_scores"]
    batch_size = data.batch.batch_size[0]

    if multi_turn:
        loss_mask = data.batch["loss_mask"]
        response_mask = loss_mask[:, -response_length:]
    else:
        attention_mask = data.batch["attention_mask"]
        response_mask = attention_mask[:, -response_length:]

    # compute kl between ref_policy and current policy
    # When apply_kl_penalty, algorithm.use_kl_in_reward=True, so the reference model has been enabled.
    kld = core_algos.kl_penalty(data.batch["old_log_probs"], data.batch["ref_log_prob"], kl_penalty=kl_penalty)  # (batch_size, response_length)
    kld = kld * response_mask
    beta = kl_ctrl.value

    token_level_rewards = token_level_scores - beta * kld

    current_kl = masked_mean(kld, mask=response_mask, axis=-1)  # average over sequence
    current_kl = torch.mean(current_kl, dim=0).item()

    # according to https://github.com/huggingface/trl/blob/951ca1841f29114b969b57b26c7d3e80a39f75a0/trl/trainer/ppo_trainer.py#L837
    kl_ctrl.update(current_kl=current_kl, n_steps=batch_size)
    data.batch["token_level_rewards"] = token_level_rewards

    metrics = {"actor/reward_kl_penalty": current_kl, "actor/reward_kl_penalty_coeff": beta}

    return data, metrics

def apply_invalid_action_penalty(data: DataProto, invalid_action_penalty_coef=float):
    reward_tensor = data.batch['token_level_scores']
    if 'step_rewards' in data.batch.keys():
        step_rewards = data.batch['step_rewards']
    for i in range(len(data)):
        data_item = data[i]  # DataProtoItem

        if 'prompts' in data_item.batch.keys():
            prompt_ids = data_item.batch['prompts']
        else:
            response_len = data_item.batch['responses'].shape[-1]
            prompt_ids = data_item.batch['input_ids'][:-response_len]

        prompt_length = prompt_ids.shape[-1]

        valid_response_length = data_item.batch['attention_mask'][prompt_length:].sum()

        action_valids = data_item.non_tensor_batch['is_action_valid'].astype(np.float32)
        action_invalids = torch.tensor(1 - action_valids, dtype=torch.float32, device=prompt_ids.device).squeeze(0)
        # invalid action penalty
        # assert reward_tensor[i, valid_response_length - 1] != 0.0, f'i={i}'
        reward_tensor[i, valid_response_length - 1] -= invalid_action_penalty_coef * action_invalids

        if 'step_rewards' in data.batch.keys():
            step_rewards[i] -= invalid_action_penalty_coef * action_invalids
    
    valid_action_ratio = np.mean(data.non_tensor_batch['is_action_valid'].astype(np.float32)).item()
    metrics = {'episode/valid_action_ratio': valid_action_ratio}
    return data, metrics

def _make_server_generate_fn(async_rollout_manager, rollout_config, tokenizer):
    """Create a generate function that calls the vLLM HTTP server directly.

    Used by TrajectoryCollector when ServerAdapter.generate_sequences() is not available.
    """
    import uuid as _uuid
    server_handles = async_rollout_manager.server_handles
    num_servers = len(server_handles)
    response_length = rollout_config.response_length
    eos_token_id = tokenizer.eos_token_id
    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_token_id

    def generate_fn(batch: DataProto) -> DataProto:
        input_ids = batch.batch["input_ids"]       # [bsz, seq_len]
        attention_mask = batch.batch["attention_mask"]  # [bsz, seq_len]
        bsz, prompt_len = input_ids.shape

        meta = batch.meta_info
        temperature = float(meta.get("temperature", 1.0))
        do_sample = bool(meta.get("do_sample", True))
        if not do_sample:
            temperature = 0.0
        sampling_params = {
            "temperature": temperature,
            "top_p": float(meta.get("top_p", 1.0)) if do_sample else 1.0,
            "logprobs": False,
        }
        if eos_token_id is not None:
            sampling_params["stop_token_ids"] = [eos_token_id] if isinstance(eos_token_id, int) else list(eos_token_id)

        # Extract non-padded (actual) prompt token IDs (left-padded → take trailing tokens)
        # Round-robin across all vLLM servers for load balancing
        futures = []
        for i in range(bsz):
            actual_len = int(attention_mask[i].sum().item())
            actual_ids = input_ids[i, -actual_len:].tolist()
            server_handle = server_handles[i % num_servers]
            futures.append(server_handle.generate.remote(
                prompt_ids=actual_ids,
                sampling_params=dict(sampling_params),
                request_id=_uuid.uuid4().hex,
            ))

        token_outputs = ray.get(futures)  # List[TokenOutput]

        # Build padded tensors
        resp_ids_list = [list(o.token_ids) for o in token_outputs]
        full_ids_list = []
        for i in range(bsz):
            actual_prompt_len = int(attention_mask[i].sum().item())
            prompt_ids = input_ids[i, -actual_prompt_len:].tolist()
            resp = resp_ids_list[i]
            # Pad response to response_length
            resp_padded = resp[:response_length] + [pad_token_id] * max(0, response_length - len(resp))
            full_ids_list.append(prompt_ids + resp_padded)

        # Re-pad prompt part to prompt_len (left pad)
        full_ids_tensor = torch.full((bsz, prompt_len + response_length), pad_token_id, dtype=torch.long)
        attn_tensor = torch.zeros(bsz, prompt_len + response_length, dtype=torch.long)
        resp_tensor = torch.full((bsz, response_length), pad_token_id, dtype=torch.long)

        for i in range(bsz):
            actual_prompt_len = int(attention_mask[i].sum().item())
            prompt_ids = input_ids[i, -actual_prompt_len:].tolist()
            resp = resp_ids_list[i][:response_length]
            resp_padded = resp + [pad_token_id] * max(0, response_length - len(resp))
            seq = prompt_ids + resp_padded
            # Left-pad to prompt_len + response_length
            total = prompt_len + response_length
            start = total - len(seq)
            full_ids_tensor[i, start:] = torch.tensor(seq, dtype=torch.long)
            # attention_mask: 1 for prompt tokens + actual response tokens, 0 for padding
            actual_resp_len = min(len(resp), response_length)
            attn_len = len(prompt_ids) + actual_resp_len
            attn_tensor[i, start:start + attn_len] = 1
            # responses field
            resp_tensor[i, :actual_resp_len] = torch.tensor(resp[:actual_resp_len], dtype=torch.long)

        # Compute position_ids
        position_ids = (attn_tensor.cumsum(dim=-1) - 1).clamp(min=0)

        output = DataProto.from_dict(tensors={
            "input_ids": full_ids_tensor,
            "attention_mask": attn_tensor,
            "position_ids": position_ids,
            "responses": resp_tensor,
        }, non_tensors={}, meta_info=batch.meta_info)
        return output

    return generate_fn


def compute_response_mask(data: DataProto):
    """Compute the attention mask for the response part of the sequence.

    This function extracts the portion of the attention mask that corresponds to the model's response,
    which is used for masking computations that should only apply to response tokens.

    Args:
        data (DataProto): The data containing batched model outputs and inputs.

    Returns:
        torch.Tensor: The attention mask for the response tokens.
    """
    responses = data.batch["responses"]
    response_length = responses.size(1)
    attention_mask = data.batch["attention_mask"]
    return attention_mask[:, -response_length:]


def compute_advantage(data: DataProto, adv_estimator, gamma=1.0, lam=1.0, num_repeat=1, multi_turn=False, norm_adv_by_std_in_grpo=True, compute_mean_std_cross_steps=True, step_advantage_w=1.0, **kwargs):
    """Compute advantage estimates for policy optimization.

    This function computes advantage estimates using various estimators like GAE, GRPO, REINFORCE++, etc.
    The advantage estimates are used to guide policy optimization in RL algorithms.

    Args:
        data (DataProto): The data containing batched model outputs and inputs.
        adv_estimator: The advantage estimator to use (e.g., GAE, GRPO, REINFORCE++).
        gamma (float, optional): Discount factor for future rewards. Defaults to 1.0.
        lam (float, optional): Lambda parameter for GAE. Defaults to 1.0.
        num_repeat (int, optional): Number of times to repeat the computation. Defaults to 1.
        multi_turn (bool, optional): Whether the data is from a multi-turn conversation. Defaults to False.
        norm_adv_by_std_in_grpo (bool, optional): Whether to normalize advantages by standard deviation in GRPO. Defaults to True.
        compute_mean_std_cross_steps (bool, optional): For GRPO/TACA in multi-turn mode, whether group
            mean/std are computed across all step rows (True) or after deduplicating by ``traj_uid``
            (False, episode-level). Defaults to True.

    Returns:
        DataProto: The updated data with computed advantages and returns.
    """
    # Back-compatible with trainers that do not compute response mask in fit
    if "response_mask" not in data.batch:
        data.batch["response_mask"] = compute_response_mask(data)
    padded_data = None
    padding = data.non_tensor_batch.get("is_rollout_padding")
    if padding is not None and adv_estimator in (AdvantageEstimator.GRPO, AdvantageEstimator.TACA):
        padded_data = data
        data = data.select_idxs(~padding)

    # prepare response group
    # TODO: add other ways to estimate advantages
    if adv_estimator == AdvantageEstimator.GAE:
        advantages, returns = core_algos.compute_gae_advantage_return(
            token_level_rewards=data.batch["token_level_rewards"],
            values=data.batch["values"],
            response_mask=data.batch["response_mask"],
            gamma=gamma,
            lam=lam,
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
        if kwargs.get("use_pf_ppo", False):
            data = core_algos.compute_pf_ppo_reweight_data(
                data,
                kwargs.get("pf_ppo_reweight_method", "pow"),
                kwargs.get("pf_ppo_weight_pow", 2.0),
            )
    elif adv_estimator == AdvantageEstimator.GRPO:
        # TODO: test on more adv estimator type
        grpo_calculation_mask = data.batch["response_mask"]
        if multi_turn:
            # If multi-turn, replace the mask with the relevant part of loss_mask
            response_length = grpo_calculation_mask.size(1)  # Get length from the initial response mask
            grpo_calculation_mask = data.batch["loss_mask"][:, -response_length:]  # This mask is the one intended for GRPO
        # Call compute_grpo_outcome_advantage with parameters matching its definition
        advantages, returns = core_algos.compute_grpo_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=grpo_calculation_mask,
            index=data.non_tensor_batch["uid"],
            traj_index=data.non_tensor_batch.get('traj_uid', None),
            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
            compute_mean_std_cross_steps=compute_mean_std_cross_steps,
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.TACA:
        taca_calculation_mask = data.batch["response_mask"]
        if multi_turn:
            response_length = taca_calculation_mask.size(1)
            taca_calculation_mask = data.batch["loss_mask"][:, -response_length:]
        advantages, returns = core_algos.compute_taca_outcome_advantage(
            tool_token_mask=data.batch["tool_token_mask"],
            tool_decision_mask=data.batch["tool_decision_mask"],
            direct_decision_mask=data.batch["direct_decision_mask"],
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=taca_calculation_mask,
            index=data.non_tensor_batch["uid"],
            traj_index=data.non_tensor_batch.get("traj_uid", None),
            step_tool_calling=data.non_tensor_batch.get("step_tool_calling", None),
            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
            compute_mean_std_cross_steps=compute_mean_std_cross_steps,
            config=kwargs.get("config", None),
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.GRPO_PASSK:
        advantages, returns = core_algos.compute_grpo_passk_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=data.batch["response_mask"],
            index=data.non_tensor_batch["uid"],
            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.REINFORCE_PLUS_PLUS_BASELINE:
        advantages, returns = core_algos.compute_reinforce_plus_plus_baseline_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=data.batch["response_mask"],
            index=data.non_tensor_batch["uid"],
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.REINFORCE_PLUS_PLUS:
        advantages, returns = core_algos.compute_reinforce_plus_plus_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=data.batch["response_mask"],
            gamma=gamma,
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.REMAX:
        advantages, returns = core_algos.compute_remax_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            reward_baselines=data.batch["reward_baselines"],
            response_mask=data.batch["response_mask"],
        )

        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.RLOO:
        advantages, returns = core_algos.compute_rloo_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=data.batch["response_mask"],
            index=data.non_tensor_batch["uid"],
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    else:
        raise NotImplementedError
    if padded_data is not None:
        for key in ("advantages", "returns"):
            values = data.batch[key]
            expanded = values.new_zeros((len(padded_data), *values.shape[1:]))
            expanded[~padding] = values
            padded_data.batch[key] = expanded
        return padded_data
    return data


@contextmanager
def _timer(name: str, timing_raw: Dict[str, float]):
    """Context manager for timing code execution.

    This utility function measures the execution time of code within its context
    and accumulates the timing information in the provided dictionary.

    Args:
        name (str): The name/identifier for this timing measurement.
        timing_raw (Dict[str, float]): Dictionary to store timing information.

    Yields:
        None: This is a context manager that yields control back to the code block.
    """
    with Timer(name=name, logger=None) as timer:
        yield
    if name not in timing_raw:
        timing_raw[name] = 0
    timing_raw[name] += timer.last


class RayPPOTrainer:
    """
    Note that this trainer runs on the driver process on a single CPU/GPU node.
    """

    # TODO: support each role have individual ray_worker_group_cls,
    # i.e., support different backend of different role
    def __init__(
        self,
        config,
        tokenizer,
        role_worker_mapping: dict[Role, WorkerType],
        resource_pool_manager: ResourcePoolManager,
        ray_worker_group_cls: RayWorkerGroup = RayWorkerGroup,
        processor=None,
        reward_fn=None,
        val_reward_fn=None,
        train_dataset: Optional[Dataset] = None,
        val_dataset: Optional[Dataset] = None,
        collate_fn=None,
        train_sampler: Optional[Sampler] = None,
        device_name="cuda",
        traj_collector: TrajectoryCollector = None,
        envs=None,
        val_envs=None,
    ):
        """Initialize distributed PPO trainer with Ray backend."""

        self.tokenizer = tokenizer
        self.processor = processor
        self.config = config
        self.reward_fn = reward_fn
        self.val_reward_fn = val_reward_fn
        self.envs = envs
        self.val_envs = val_envs
        self.traj_collector = traj_collector

        self.hybrid_engine = config.actor_rollout_ref.hybrid_engine
        assert self.hybrid_engine, "Currently, only support hybrid engine"

        if self.hybrid_engine:
            assert Role.ActorRollout in role_worker_mapping, f"{role_worker_mapping.keys()=}"

        self.role_worker_mapping = role_worker_mapping
        self.resource_pool_manager = resource_pool_manager
        self.use_reference_policy = Role.RefPolicy in role_worker_mapping
        self.use_rm = Role.RewardModel in role_worker_mapping
        self.ray_worker_group_cls = ray_worker_group_cls
        self.device_name = device_name
        self.validation_generations_logger = ValidationGenerationsLogger()
        self.best_val_success_rate = None
        self.best_val_success_rate_step = None
        self.best_val_success_rate_checkpoint_dir = None
        self.best_val_success_rate_actor_path = None
        self.taca_anchor_buffer: list[DataProto] = []
        if config.data.get("seed") is not None:
            np.random.seed(config.data.seed)

        # if ref_in_actor is True, the reference policy will be actor without lora applied
        self.ref_in_actor = config.actor_rollout_ref.model.get('lora_rank', 0) > 0

        # define in-reward KL control
        # kl loss control currently not suppoorted
        if config.algorithm.use_kl_in_reward:
            self.kl_ctrl_in_reward = core_algos.get_kl_controller(config.algorithm.kl_ctrl)

        if self.config.algorithm.adv_estimator == AdvantageEstimator.GAE:
            self.use_critic = True
        elif self.config.algorithm.adv_estimator in [
            AdvantageEstimator.GRPO,
            AdvantageEstimator.TACA,
            AdvantageEstimator.GRPO_PASSK,
            AdvantageEstimator.REINFORCE_PLUS_PLUS,
            AdvantageEstimator.REMAX,
            AdvantageEstimator.RLOO,
            AdvantageEstimator.REINFORCE_PLUS_PLUS_BASELINE
        ]:
            self.use_critic = False
        else:
            raise NotImplementedError

        self._validate_config()
        self._create_dataloader(train_dataset, val_dataset, collate_fn, train_sampler)

    @staticmethod
    def _cfg_get(config, key, default=None):
        if config is None:
            return default
        if hasattr(config, "get"):
            return config.get(key, default)
        return getattr(config, key, default)

    def _taca_config(self):
        return self.config.algorithm.get("taca", None)

    def _taca_anchor_enabled(self) -> bool:
        adv_estimator = self.config.algorithm.adv_estimator
        is_taca = adv_estimator == AdvantageEstimator.TACA or adv_estimator == AdvantageEstimator.TACA.value
        taca_config = self._taca_config()
        return (
            is_taca
            and bool(self._cfg_get(taca_config, "enable_anchor_replay", False))
            and float(self._cfg_get(taca_config, "anchor_coef", 0.0)) > 0.0
            and int(self._cfg_get(taca_config, "anchor_replay_batch_size", 0)) > 0
        )

    def _refresh_taca_anchor_buffer(self, batch: DataProto, metrics: dict) -> None:
        taca_config = self._taca_config()
        buffer_size = int(self._cfg_get(taca_config, "anchor_buffer_size", 512))
        if buffer_size <= 0:
            self.taca_anchor_buffer = []
            metrics["taca_anchor/added_rows"] = 0
            metrics["taca_anchor/buffer_size"] = 0
            return

        tool_rows = np.asarray(batch.non_tensor_batch["step_tool_calling"], dtype=bool)
        correct = np.asarray(batch.non_tensor_batch["trajectory_answer_correct"], dtype=bool)
        eligible = tool_rows & correct
        if "is_rollout_padding" in batch.non_tensor_batch:
            eligible &= ~batch.non_tensor_batch["is_rollout_padding"]
        candidate = torch.as_tensor(eligible, device=batch.batch["responses"].device)
        anchor_mask = batch.batch["tool_token_mask"].bool() & batch.batch["response_mask"].bool()
        has_span = anchor_mask.any(dim=-1)
        keep_idxs = (candidate & has_span).nonzero(as_tuple=True)[0]
        metrics["taca_anchor/candidate_rows"] = int(candidate.sum())
        metrics["taca_anchor/skipped_empty_mask"] = int((candidate & ~has_span).sum())
        metrics["taca_anchor/added_rows"] = len(keep_idxs)

        if len(keep_idxs):
            keys = ["responses", "input_ids", "attention_mask", "position_ids"]
            if "prompts" in batch.batch:
                keys.append("prompts")
            selected = batch.select(keys, ["uid", "multi_modal_inputs"], meta_info_keys=[])[keep_idxs].to("cpu")
            selected.batch["taca_anchor_mask"] = anchor_mask[keep_idxs].cpu()
            self.taca_anchor_buffer.extend(selected.split(1))

        if len(self.taca_anchor_buffer) > buffer_size:
            self.taca_anchor_buffer = self.taca_anchor_buffer[-buffer_size:]

        metrics["taca_anchor/buffer_size"] = len(self.taca_anchor_buffer)

    def _sample_taca_anchor_replay(self, batch: DataProto, metrics: dict) -> Optional[DataProto]:
        if not self._taca_anchor_enabled():
            return None
        self._refresh_taca_anchor_buffer(batch, metrics)
        config = self._taca_config()
        count = min(int(config.anchor_replay_batch_size), len(self.taca_anchor_buffer))
        metrics["taca_anchor/replay_rows"] = count
        if not count:
            return None

        actor = self.config.actor_rollout_ref.actor
        dp_size = self.actor_rollout_wg.world_size // actor.ulysses_sequence_parallel_size
        global_mini_size = actor.ppo_mini_batch_size * self.config.actor_rollout_ref.rollout.n
        if global_mini_size % dp_size or len(batch) % dp_size:
            raise ValueError("PPO rollout and mini-batch sizes must be divisible by actor DP size")
        updates = math.ceil(len(batch) / global_mini_size) * actor.ppo_epochs
        indices = np.random.choice(len(self.taca_anchor_buffer), size=count, replace=False)
        replay = DataProto.concat([self.taca_anchor_buffer[i] for i in indices])

        sizes = np.full(updates, count // updates, dtype=int)
        sizes[np.random.choice(updates, size=count % updates, replace=False)] += 1
        blocks = []
        offset = 0
        for size in sizes:
            indices = np.arange(offset, offset + size)
            padded = np.pad(indices, (0, -size % dp_size), constant_values=-1)
            blocks.append(padded.reshape(-1, dp_size).T)
            offset += size
        order = np.concatenate(blocks, axis=1).reshape(-1)
        replay = replay[order.clip(min=0)]
        replay.batch["taca_anchor_mask"][order < 0] = 0
        replay.meta_info = {
            "rows_per_step": [block.shape[1] for block in blocks],
            "global_token_num": replay.batch["attention_mask"].sum(-1).tolist(),
            "anchor_coef": float(config.anchor_coef),
        }
        return replay

    def _validate_config(self):
        config = self.config
        # number of GPUs total
        n_gpus = config.trainer.n_gpus_per_node * config.trainer.nnodes

        # 1. Check total batch size for data correctness
        real_train_batch_size = config.data.train_batch_size * config.actor_rollout_ref.rollout.n
        assert real_train_batch_size % n_gpus == 0, f"real_train_batch_size ({real_train_batch_size}) must be divisible by total n_gpus ({n_gpus})."

        # A helper function to check "micro_batch_size" vs "micro_batch_size_per_gpu"
        # We throw an error if the user sets both. The new convention is "..._micro_batch_size_per_gpu".
        def check_mutually_exclusive(mbs, mbs_per_gpu, name: str):
            settings = {
                "actor_rollout_ref.actor": "micro_batch_size",
                "critic": "micro_batch_size",
                "reward_model": "micro_batch_size",
                "actor_rollout_ref.ref": "log_prob_micro_batch_size",
                "actor_rollout_ref.rollout": "log_prob_micro_batch_size",
            }

            if name in settings:
                param = settings[name]
                param_per_gpu = f"{param}_per_gpu"

                if mbs is None and mbs_per_gpu is None:
                    raise ValueError(f"[{name}] Please set at least one of '{name}.{param}' or '{name}.{param_per_gpu}'.")

                if mbs is not None and mbs_per_gpu is not None:
                    raise ValueError(f"[{name}] You have set both '{name}.{param}' AND '{name}.{param_per_gpu}'. Please remove '{name}.{param}' because only '*_{param_per_gpu}'" + "is supported (the former is deprecated).")

        if not config.actor_rollout_ref.actor.use_dynamic_bsz:
            # actor: ppo_micro_batch_size vs. ppo_micro_batch_size_per_gpu
            check_mutually_exclusive(
                config.actor_rollout_ref.actor.ppo_micro_batch_size,
                config.actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu,
                "actor_rollout_ref.actor",
            )

            if self.use_reference_policy:
                # reference: log_prob_micro_batch_size vs. log_prob_micro_batch_size_per_gpu
                check_mutually_exclusive(
                    config.actor_rollout_ref.ref.log_prob_micro_batch_size,
                    config.actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu,
                    "actor_rollout_ref.ref",
                )

            #  The rollout section also has log_prob_micro_batch_size vs. log_prob_micro_batch_size_per_gpu
            check_mutually_exclusive(
                config.actor_rollout_ref.rollout.log_prob_micro_batch_size,
                config.actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu,
                "actor_rollout_ref.rollout",
            )

        if self.use_critic and not config.critic.use_dynamic_bsz:
            # Check for critic micro-batch size conflicts
            check_mutually_exclusive(config.critic.ppo_micro_batch_size, config.critic.ppo_micro_batch_size_per_gpu, "critic")

        # Check for reward model micro-batch size conflicts
        if config.reward_model.enable and not config.reward_model.use_dynamic_bsz:
            check_mutually_exclusive(config.reward_model.micro_batch_size, config.reward_model.micro_batch_size_per_gpu, "reward_model")

        # Actor
        # check if train_batch_size is larger than ppo_mini_batch_size
        # if NOT dynamic_bsz, we must ensure:
        #    ppo_mini_batch_size is divisible by ppo_micro_batch_size
        #    ppo_micro_batch_size * sequence_parallel_size >= n_gpus
        if not config.actor_rollout_ref.actor.use_dynamic_bsz:
            # assert config.data.train_batch_size >= config.actor_rollout_ref.actor.ppo_mini_batch_size
            sp_size = config.actor_rollout_ref.actor.get("ulysses_sequence_parallel_size", 1)
            if config.actor_rollout_ref.actor.ppo_micro_batch_size is not None:
                assert config.actor_rollout_ref.actor.ppo_mini_batch_size % config.actor_rollout_ref.actor.ppo_micro_batch_size == 0
                assert config.actor_rollout_ref.actor.ppo_micro_batch_size * sp_size >= n_gpus

        assert config.actor_rollout_ref.actor.loss_agg_mode in [
            "token-mean",
            "seq-mean-token-sum",
            "seq-mean-token-mean",
            "seq-mean-token-sum-norm",
        ], f"Invalid loss_agg_mode: {config.actor_rollout_ref.actor.loss_agg_mode}"

        if config.algorithm.use_kl_in_reward and config.actor_rollout_ref.actor.use_kl_loss:
            print("NOTICE: You have both enabled in-reward kl and kl loss.")

        # critic
        if self.use_critic and not config.critic.use_dynamic_bsz:
            # assert config.data.train_batch_size >= config.critic.ppo_mini_batch_size
            sp_size = config.critic.get("ulysses_sequence_parallel_size", 1)
            if config.critic.ppo_micro_batch_size is not None:
                assert config.critic.ppo_mini_batch_size % config.critic.ppo_micro_batch_size == 0
                assert config.critic.ppo_micro_batch_size * sp_size >= n_gpus

        # Check if use_remove_padding is enabled when using sequence parallelism for fsdp
        if config.actor_rollout_ref.actor.strategy == "fsdp" and (config.actor_rollout_ref.actor.get("ulysses_sequence_parallel_size", 1) > 1 or config.actor_rollout_ref.ref.get("ulysses_sequence_parallel_size", 1) > 1):
            assert config.actor_rollout_ref.model.use_remove_padding, "When using sequence parallelism for actor/ref policy, you must enable `use_remove_padding`."

        if self.use_critic and config.critic.strategy == "fsdp":
            if config.critic.get("ulysses_sequence_parallel_size", 1) > 1:
                assert config.critic.model.use_remove_padding, "When using sequence parallelism for critic, you must enable `use_remove_padding`."

        if config.data.get("val_batch_size", None) is not None:
            print("WARNING: val_batch_size is deprecated." + " Validation datasets are sent to inference engines as a whole batch," + " which will schedule the memory themselves.")

        # check eval config
        if config.actor_rollout_ref.rollout.val_kwargs.do_sample:
            assert config.actor_rollout_ref.rollout.temperature > 0, "validation gen temperature should be greater than 0 when enabling do_sample"

        # check multi_turn with tool config
        if config.actor_rollout_ref.rollout.multi_turn.enable:
            assert config.actor_rollout_ref.rollout.multi_turn.tool_config_path is not None, "tool_config_path must be set when enabling multi_turn with tool, due to no role-playing support"
            assert config.algorithm.adv_estimator in [AdvantageEstimator.GRPO, AdvantageEstimator.TACA], "only GRPO and TACA are tested for multi-turn with tool"

        print("[validate_config] All configuration checks passed successfully!")

    def _create_dataloader(self, train_dataset, val_dataset, collate_fn, train_sampler):
        """
        Creates the train and validation dataloaders.
        """
        # TODO: we have to make sure the batch size is divisible by the dp size
        from verl.trainer.main_ppo import create_rl_dataset, create_rl_sampler

        if train_dataset is None:
            train_dataset = create_rl_dataset(self.config.data.train_files, self.config.data, self.tokenizer, self.processor)
        if val_dataset is None:
            val_dataset = create_rl_dataset(self.config.data.val_files, self.config.data, self.tokenizer, self.processor)
        self.train_dataset, self.val_dataset = train_dataset, val_dataset

        if train_sampler is None:
            train_sampler = create_rl_sampler(self.config.data, self.train_dataset)
        if collate_fn is None:
            from verl.utils.dataset.rl_dataset import collate_fn as default_collate_fn

            collate_fn = default_collate_fn

        self.train_dataloader = StatefulDataLoader(
            dataset=self.train_dataset,
            batch_size=self.config.data.get("gen_batch_size", self.config.data.train_batch_size),
            num_workers=self.config.data.get("dataloader_num_workers", 8),
            drop_last=True,
            collate_fn=collate_fn,
            sampler=train_sampler,
        )

        val_batch_size = self.config.data.val_batch_size  # Prefer config value if set
        if val_batch_size is None:
            val_batch_size = len(self.val_dataset)

        self.val_dataloader = StatefulDataLoader(
            dataset=self.val_dataset,
            batch_size=val_batch_size,
            num_workers=self.config.data.get("dataloader_num_workers", 8),
            shuffle=False,
            drop_last=False,
            collate_fn=collate_fn,
        )

        assert len(self.train_dataloader) >= 1, "Train dataloader is empty!"
        assert len(self.val_dataloader) >= 1, "Validation dataloader is empty!"

        print(f"Size of train dataloader: {len(self.train_dataloader)}, Size of val dataloader: {len(self.val_dataloader)}")

        total_training_steps = len(self.train_dataloader) * self.config.trainer.total_epochs

        if self.config.trainer.total_training_steps is not None:
            total_training_steps = self.config.trainer.total_training_steps

        self.total_training_steps = total_training_steps
        print(f"Total training steps: {self.total_training_steps}")

        try:
            OmegaConf.set_struct(self.config, True)
            with open_dict(self.config):
                if OmegaConf.select(self.config, "actor_rollout_ref.actor.optim"):
                    self.config.actor_rollout_ref.actor.optim.total_training_steps = total_training_steps
                if OmegaConf.select(self.config, "critic.optim"):
                    self.config.critic.optim.total_training_steps = total_training_steps
        except Exception as e:
            print(f"Warning: Could not set total_training_steps in config. Structure missing? Error: {e}")

    def _dump_generations(self, inputs, outputs, scores, reward_extra_infos_dict, dump_path):
        """Dump rollout/validation samples as JSONL."""
        os.makedirs(dump_path, exist_ok=True)
        filename = os.path.join(dump_path, f"{self.global_steps}.jsonl")

        n = len(inputs)
        base_data = {
            "input": inputs,
            "output": outputs,
            "score": scores,
            "step": [self.global_steps] * n,
        }

        for k, v in reward_extra_infos_dict.items():
            if len(v) == n:
                base_data[k] = v

        with open(filename, "w") as f:
            for i in range(n):
                entry = {k: v[i] for k, v in base_data.items()}
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")

        print(f"Dumped generations to {filename}")

    def _maybe_log_val_generations(self, inputs, outputs, scores):
        """Log a table of validation samples to the configured logger (wandb or swanlab)"""

        generations_to_log = self.config.trainer.log_val_generations

        if generations_to_log == 0:
            return

        import numpy as np

        # Create tuples of (input, output, score) and sort by input text
        samples = list(zip(inputs, outputs, scores))
        samples.sort(key=lambda x: x[0])  # Sort by input text

        # Use fixed random seed for deterministic shuffling
        rng = np.random.RandomState(42)
        rng.shuffle(samples)

        # Take first N samples after shuffling
        samples = samples[:generations_to_log]

        # Log to each configured logger
        self.validation_generations_logger.log(self.config.trainer.logger, samples, self.global_steps)

    def _validate(self):
        reward_tensor_lst = []
        data_source_lst = []
        tool_calling_list = []
        traj_uid_list = []
        success_rate_dict = {}

        # Lists to collect samples for the table
        sample_inputs = []
        sample_outputs = []
        sample_scores = []
        sample_input_ids_list = []  # per-step raw_prompt_ids for observation logging
        sample_tool_responses = []  # per-step tool_response
        sample_questions = []  # raw question text per trajectory
        sample_ground_truths = []  # ground truth per trajectory

        for test_data in self.val_dataloader:
            test_batch = DataProto.from_single_dict(test_data)

            # repeat test batch
            test_batch = test_batch.repeat(repeat_times=self.config.actor_rollout_ref.rollout.val_kwargs.n, interleave=True)

            # we only do validation on rule-based rm
            if self.config.reward_model.enable and test_batch[0].non_tensor_batch["reward_model"]["style"] == "model":
                return {}

            # Store original inputs (input_ids may not exist in new dataset format)
            if "input_ids" in test_batch.batch.keys():
                input_ids = test_batch.batch["input_ids"]
                input_texts = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in input_ids]
            elif "raw_prompt" in test_batch.non_tensor_batch:
                input_texts = [str(p) for p in test_batch.non_tensor_batch["raw_prompt"]]
            else:
                input_texts = [""] * test_batch.batch.batch_size[0]
            sample_inputs.extend(input_texts)

            # Extract raw question and ground_truth from env_kwargs before pop
            if "env_kwargs" in test_batch.non_tensor_batch:
                for ek in test_batch.non_tensor_batch["env_kwargs"]:
                    sample_questions.append(ek.get("question", ""))
                    sample_ground_truths.append(ek.get("ground_truth", ""))
            else:
                sample_questions.extend([""] * len(input_texts))
                sample_ground_truths.extend([""] * len(input_texts))

            candidate_batch_keys = ["input_ids", "attention_mask", "position_ids"]
            batch_keys_to_pop = [k for k in candidate_batch_keys if k in test_batch.batch.keys()]
            non_tensor_batch_keys_to_pop = [k for k in ["raw_prompt_ids", "data_source"] if k in test_batch.non_tensor_batch]
            if "multi_modal_data" in test_batch.non_tensor_batch:
                non_tensor_batch_keys_to_pop.append("multi_modal_data")
            if "raw_prompt" in test_batch.non_tensor_batch:
                non_tensor_batch_keys_to_pop.append("raw_prompt")
            if "tools_kwargs" in test_batch.non_tensor_batch:
                non_tensor_batch_keys_to_pop.append("tools_kwargs")
            if "env_kwargs" in test_batch.non_tensor_batch:
                non_tensor_batch_keys_to_pop.append("env_kwargs")
            if "interaction_kwargs" in test_batch.non_tensor_batch:
                non_tensor_batch_keys_to_pop.append("interaction_kwargs")
            if "index" in test_batch.non_tensor_batch:
                non_tensor_batch_keys_to_pop.append("index")
            test_gen_batch = test_batch.pop(
                batch_keys=batch_keys_to_pop,
                non_tensor_batch_keys=non_tensor_batch_keys_to_pop,
            )

            test_gen_batch.meta_info = {
                "eos_token_id": self.tokenizer.eos_token_id,
                "pad_token_id": self.tokenizer.pad_token_id,
                "recompute_log_prob": False,
                "do_sample": self.config.actor_rollout_ref.rollout.val_kwargs.do_sample,
                "validate": True,
            }
            print(f"test_gen_batch meta info: {test_gen_batch.meta_info}")

            # # pad to be divisible by dp_size
            # test_gen_batch_padded, pad_size = pad_dataproto_to_divisor(test_gen_batch, self.actor_rollout_wg.world_size)
            # test_output_gen_batch_padded = self.actor_rollout_wg.generate_sequences(test_gen_batch_padded)

            # # unpad
            # test_output_gen_batch = unpad_dataproto(test_output_gen_batch_padded, pad_size=pad_size)

            ################ agent-environment loop ###############
            self.actor_rollout_wg.sync_to_rollout_mode()
            val_generate_fn = _make_server_generate_fn(
                self.async_rollout_manager,
                self.config.actor_rollout_ref.rollout,
                self.tokenizer,
            )
            test_output_gen_batch = self.traj_collector.multi_turn_loop(
                                                    gen_batch=test_gen_batch,
                                                    actor_rollout_wg=self.actor_rollout_wg,
                                                    envs=self.val_envs,
                                                    is_train=False,
                                                    generate_fn=val_generate_fn,
                                                    )
            self.actor_rollout_wg.sync_to_trainer_mode()
            print('validation generation end')
            del test_batch
            test_batch = test_output_gen_batch
            # Store generated outputs, per-step raw_prompt_ids (observation only), and tool_response
            output_ids = test_output_gen_batch.batch["responses"]
            output_texts = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in output_ids]
            sample_outputs.extend(output_texts)
            if "prompts" in test_output_gen_batch.batch.keys():
                step_prompt_ids = test_output_gen_batch.batch["prompts"]
            else:
                # multi_turn_loop + async server path: input_ids = [prompt (left-padded) | response]
                # Extract prompt portion by removing the response suffix
                response_len = test_output_gen_batch.batch["responses"].shape[-1]
                step_prompt_ids = test_output_gen_batch.batch["input_ids"][:, :-response_len] if response_len > 0 else test_output_gen_batch.batch["input_ids"]
            sample_input_ids_list.extend([ids for ids in step_prompt_ids])
            if "tool_response" in test_output_gen_batch.non_tensor_batch:
                sample_tool_responses.extend(test_output_gen_batch.non_tensor_batch["tool_response"].tolist())
            else:
                sample_tool_responses.extend([""] * len(output_texts))

            # test_batch = test_batch.union(test_output_gen_batch)

            # evaluate using reward_function
            result = self.val_reward_fn(test_batch, return_dict=True)
            reward_tensor = result["reward_tensor"]
            scores = reward_tensor.sum(-1).cpu().tolist()
            sample_scores.extend(scores)

            reward_tensor_lst.append(reward_tensor)
            data_source_lst.append(test_batch.non_tensor_batch.get('data_source', ['unknown'] * reward_tensor.shape[0]))
            tool_calling_list.append(test_output_gen_batch.non_tensor_batch['tool_callings'])
            traj_uid_list.append(test_output_gen_batch.non_tensor_batch['traj_uid'])
            # success rate
            for k in test_batch.non_tensor_batch.keys():
                if 'success_rate' in k:
                    if k not in success_rate_dict:
                        success_rate_dict[k] = []
                    success_rate_dict[k].append(test_batch.non_tensor_batch[k][0])
                    # all success_rate should be the same
                    for i in range(1, len(test_batch.non_tensor_batch[k])):
                        assert test_batch.non_tensor_batch[k][0] == test_batch.non_tensor_batch[k][i], f'not all success_rate are the same, 0: {test_batch.non_tensor_batch[k][0]}, {i}: {test_batch.non_tensor_batch[k][i]}'

        self._maybe_log_val_generations(inputs=sample_inputs, outputs=sample_outputs, scores=sample_scores)

        # Save validation outputs to JSON file, grouped by traj_uid
        # Each step's input_ids contains the full observation (question + memory_context with tool_responses)
        # and responses contains the model's output for that step
        val_output_dir = os.path.join(self.config.trainer.default_local_dir, "val_outputs")
        os.makedirs(val_output_dir, exist_ok=True)
        val_output_path = os.path.join(val_output_dir, f"val_step_{self.global_steps}.json")
        all_data_sources = np.concatenate(data_source_lst, axis=0).tolist()
        all_traj_uids = np.concatenate(traj_uid_list, axis=0).tolist()
        # Build traj_uid -> question/ground_truth mapping from original batch order
        unique_traj_uids_ordered = list(dict.fromkeys(all_traj_uids))  # preserves order, deduplicates
        traj_uid_to_meta = {}
        for idx, uid in enumerate(unique_traj_uids_ordered):
            traj_uid_to_meta[uid] = {
                "question": sample_questions[idx] if idx < len(sample_questions) else "",
                "ground_truth": sample_ground_truths[idx] if idx < len(sample_ground_truths) else "",
            }
        # Group steps by traj_uid, recording observation, response, and tool_response per step
        traj_records = {}
        for i in range(len(sample_outputs)):
            uid = all_traj_uids[i]
            obs_text = self.tokenizer.decode(sample_input_ids_list[i], skip_special_tokens=True)
            resp_text = sample_outputs[i]
            tool_resp = sample_tool_responses[i] if i < len(sample_tool_responses) else ""
            if uid not in traj_records:
                meta = traj_uid_to_meta.get(uid, {})
                traj_records[uid] = {
                    "question": meta.get("question", ""),
                    "ground_truth": meta.get("ground_truth", ""),
                    "data_source": all_data_sources[i] if i < len(all_data_sources) else "unknown",
                    "score": sample_scores[i],
                    "steps": [],
                }
            traj_records[uid]["steps"].append({
                "observation": obs_text,
                "response": resp_text,
                "tool_response": tool_resp,
            })
        val_records = list(traj_records.values())
        with open(val_output_path, "w", encoding="utf-8") as f:
            json.dump(val_records, f, ensure_ascii=False, indent=2)
        print(f"Validation outputs saved to {val_output_path} ({len(val_records)} trajectories)")

        reward_tensor = torch.cat(reward_tensor_lst, dim=0).sum(-1).cpu()  # (batch_size,)
        data_sources = np.concatenate(data_source_lst, axis=0)
        tool_callings = np.concatenate(tool_calling_list, axis=0)
        traj_uids = np.concatenate(traj_uid_list, axis=0)


        success_rate = {k: np.mean(v) for k, v in success_rate_dict.items()}

        # Episode rewards are repeated on each generated turn. Count each
        # trajectory once so extra tool turns cannot reweight accuracy.
        _, trajectory_indices = np.unique(traj_uids, return_index=True)
        data_source_reward = {}
        for i in trajectory_indices:
            data_source = data_sources[i]
            if data_source not in data_source_reward:
                data_source_reward[data_source] = []
            data_source_reward[data_source].append(reward_tensor[i].item())

        # evaluate tool call based on data source
        # the values in tool_callings represent the tool call count for each trajectory; however, since the batch is expanded by step, we only need to take one value for each unique trajectories.
        data_source_tool_calling = {}
        unique_traj_uid, unique_idx = np.unique(traj_uids, return_index=True)
        unique_data_sources = data_sources[unique_idx]
        unique_tool_callings = tool_callings[unique_idx]

        for i in range(unique_tool_callings.shape[0]):
            data_source = unique_data_sources[i]
            if data_source not in data_source_tool_calling:
                data_source_tool_calling[data_source] = []
            data_source_tool_calling[data_source].append(unique_tool_callings[i].item())

        metric_dict = {}
        for data_source, rewards in data_source_reward.items():
            metric_dict[f'val/{data_source}/test_score'] = np.mean(rewards)

        for data_source, tool_calls in data_source_tool_calling.items():
            metric_dict[f'val/{data_source}/tool_call_count/mean'] = np.mean(tool_calls)
            metric_dict[f'val/{data_source}/tool_call_count/max'] = np.max(tool_calls)
            metric_dict[f'val/{data_source}/tool_call_count/min'] = np.min(tool_calls)

        for k, v in success_rate.items():
            metric_dict[f'val/{k}'] = v

        # Aggregate trajectories directly rather than averaging unequal batches.
        for data_source, rewards in data_source_reward.items():
            metric_dict[f'val/{data_source}_success_rate'] = float(np.mean(rewards))
            metric_dict[f'val/{data_source}/num_trajectories'] = len(rewards)
        metric_dict["val/success_rate"] = float(reward_tensor[trajectory_indices].mean())
        metric_dict["val/macro_accuracy"] = float(np.mean([
            np.mean(rewards) for rewards in data_source_reward.values()
        ]))
        metric_dict["val/num_trajectories"] = len(trajectory_indices)
        return metric_dict

    def init_workers(self):
        """Initialize distributed training workers using Ray backend.

        Creates:
        1. Ray resource pools from configuration
        2. Worker groups for each role (actor, critic, etc.)
        """
        self.resource_pool_manager.create_resource_pool()

        self.resource_pool_to_cls = {pool: {} for pool in self.resource_pool_manager.resource_pool_dict.values()}

        # create actor and rollout
        if self.hybrid_engine:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.ActorRollout)
            actor_rollout_cls = RayClassWithInitArgs(
                cls=self.role_worker_mapping[Role.ActorRollout],
                config=self.config.actor_rollout_ref,
                role="actor_rollout",
            )
            self.resource_pool_to_cls[resource_pool]["actor_rollout"] = actor_rollout_cls
        else:
            raise NotImplementedError

        # create critic
        if self.use_critic:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.Critic)
            critic_cls = RayClassWithInitArgs(cls=self.role_worker_mapping[Role.Critic], config=self.config.critic)
            self.resource_pool_to_cls[resource_pool]["critic"] = critic_cls

        # create reference policy if needed
        if self.use_reference_policy:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.RefPolicy)
            ref_policy_cls = RayClassWithInitArgs(self.role_worker_mapping[Role.RefPolicy], config=self.config.actor_rollout_ref, role="ref")
            self.resource_pool_to_cls[resource_pool]["ref"] = ref_policy_cls

        # create a reward model if reward_fn is None
        if self.use_rm:
            # we create a RM here
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.RewardModel)
            rm_cls = RayClassWithInitArgs(self.role_worker_mapping[Role.RewardModel], config=self.config.reward_model)
            self.resource_pool_to_cls[resource_pool]["rm"] = rm_cls

        # initialize WorkerGroup
        # NOTE: if you want to use a different resource pool for each role, which can support different parallel size,
        # you should not use `create_colocated_worker_cls`.
        # Instead, directly pass different resource pool to different worker groups.
        # See https://github.com/volcengine/verl/blob/master/examples/ray/tutorial.ipynb for more information.
        all_wg = {}
        wg_kwargs = {}  # Setting up kwargs for RayWorkerGroup
        if OmegaConf.select(self.config.trainer, "ray_wait_register_center_timeout") is not None:
            wg_kwargs["ray_wait_register_center_timeout"] = self.config.trainer.ray_wait_register_center_timeout

        for resource_pool, class_dict in self.resource_pool_to_cls.items():
            worker_dict_cls = create_colocated_worker_cls(class_dict=class_dict)
            wg_dict = self.ray_worker_group_cls(resource_pool=resource_pool, ray_cls_with_init=worker_dict_cls, device_name=self.device_name, **wg_kwargs)
            spawn_wg = wg_dict.spawn(prefix_set=class_dict.keys())
            all_wg.update(spawn_wg)

        if self.use_critic:
            self.critic_wg = all_wg["critic"]
            self.critic_wg.init_model()

        if self.use_reference_policy and not self.ref_in_actor:
            self.ref_policy_wg = all_wg["ref"]
            self.ref_policy_wg.init_model()

        if self.use_rm:
            self.rm_wg = all_wg["rm"]
            self.rm_wg.init_model()

        # we should create rollout at the end so that vllm can have a better estimation of kv cache memory
        self.actor_rollout_wg = all_wg["actor_rollout"]
        self.actor_rollout_wg.init_model()

        # create async rollout manager and request scheduler
        # In the new verl (async mode), we always need to start vLLM servers via AgentLoopManager.
        # When traj_collector is set, we still init the servers but use traj_collector for generation.
        self.async_rollout_mode = False
        if self.config.actor_rollout_ref.rollout.get("mode", "async") == "async":
            from verl.experimental.agent_loop import AgentLoopManager
            actor_rollout_resource_pool = self.resource_pool_manager.get_resource_pool(Role.ActorRollout)
            self.async_rollout_manager = AgentLoopManager.create(
                config=self.config,
                worker_group=self.actor_rollout_wg,
                rollout_resource_pool=actor_rollout_resource_pool,
            )
            if self.traj_collector is None:
                self.async_rollout_mode = True

    def _should_save_best_val_success_rate_checkpoint(self):
        return self.config.trainer.get("save_best_val_success_rate_ckpt", True)

    def _get_best_val_success_rate_root(self):
        return os.path.join(self.config.trainer.default_local_dir, "best_val_success_rate")

    def _get_best_val_success_rate_metadata_path(self):
        return os.path.join(self._get_best_val_success_rate_root(), "metadata.json")

    def _load_best_val_success_rate_checkpoint_state(self):
        if not self._should_save_best_val_success_rate_checkpoint():
            return

        metadata_path = self._get_best_val_success_rate_metadata_path()
        if not os.path.exists(metadata_path):
            return

        try:
            with open(metadata_path, "r", encoding="utf-8") as f:
                metadata = json.load(f)
        except (OSError, json.JSONDecodeError) as e:
            print(f"Warning: failed to load best val/success_rate checkpoint metadata from {metadata_path}: {e}")
            return

        checkpoint_dir = metadata.get("checkpoint_dir")
        actor_path = metadata.get("actor_path")
        if actor_path is None and checkpoint_dir is not None:
            actor_path = os.path.join(checkpoint_dir, "actor")

        if actor_path is None or not os.path.exists(actor_path):
            print(
                "Warning: best val/success_rate checkpoint metadata exists but actor checkpoint is missing, "
                "will rebuild best checkpoint state from future validations."
            )
            return

        try:
            self.best_val_success_rate = float(metadata["best_score"])
            self.best_val_success_rate_step = int(metadata["global_step"])
        except (KeyError, TypeError, ValueError) as e:
            print(f"Warning: malformed best val/success_rate checkpoint metadata in {metadata_path}: {e}")
            return

        self.best_val_success_rate_checkpoint_dir = checkpoint_dir
        self.best_val_success_rate_actor_path = actor_path

    def _persist_best_val_success_rate_checkpoint_state(self):
        best_root = self._get_best_val_success_rate_root()
        os.makedirs(best_root, exist_ok=True)

        metadata = {
            "metric_name": self.config.trainer.get("best_checkpoint_metric", "val/success_rate"),
            "best_score": float(self.best_val_success_rate),
            "global_step": int(self.best_val_success_rate_step),
            "checkpoint_dir": self.best_val_success_rate_checkpoint_dir,
            "actor_path": self.best_val_success_rate_actor_path,
        }
        metadata_path = self._get_best_val_success_rate_metadata_path()
        metadata_tmp_path = metadata_path + ".tmp"
        with open(metadata_tmp_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)
        os.replace(metadata_tmp_path, metadata_path)

        tracker_path = get_checkpoint_tracker_filename(best_root)
        tracker_tmp_path = tracker_path + ".tmp"
        with open(tracker_tmp_path, "w", encoding="utf-8") as f:
            f.write(str(self.best_val_success_rate_step))
        os.replace(tracker_tmp_path, tracker_path)

    def _save_best_val_success_rate_checkpoint(self, metric_value: float):
        best_root = self._get_best_val_success_rate_root()
        new_checkpoint_dir = os.path.join(best_root, f"global_step_{self.global_steps}")
        old_checkpoint_dir = self.best_val_success_rate_checkpoint_dir

        # Best checkpoints should not participate in the rolling retention queue for regular checkpoints.
        self._save_training_state_checkpoint(
            checkpoint_dir=new_checkpoint_dir,
            actor_remote_path=None,
            critic_remote_path=None,
            max_actor_ckpt_to_keep=None,
            max_critic_ckpt_to_keep=None,
            track_for_retention=False,
        )
        actor_local_path = os.path.join(new_checkpoint_dir, "actor")

        self.best_val_success_rate = float(metric_value)
        self.best_val_success_rate_step = int(self.global_steps)
        self.best_val_success_rate_checkpoint_dir = new_checkpoint_dir
        self.best_val_success_rate_actor_path = actor_local_path
        self._persist_best_val_success_rate_checkpoint_state()

        if old_checkpoint_dir and old_checkpoint_dir != new_checkpoint_dir and os.path.exists(old_checkpoint_dir):
            shutil.rmtree(old_checkpoint_dir, ignore_errors=True)

        print(
            f"Saved new best {self.config.trainer.get('best_checkpoint_metric', 'val/success_rate')} actor checkpoint: step={self.best_val_success_rate_step}, "
            f"score={self.best_val_success_rate}, path={actor_local_path}"
        )

    def _maybe_save_best_val_success_rate_checkpoint(self, val_metrics: dict):
        if not self._should_save_best_val_success_rate_checkpoint():
            return {}

        metric_name = self.config.trainer.get("best_checkpoint_metric", "val/success_rate")
        metric_value = val_metrics.get(metric_name)
        if metric_value is None:
            return {}

        metric_value = float(metric_value)
        if not np.isfinite(metric_value):
            return {}

        is_new_best = (
            self.best_val_success_rate is None
            or self.best_val_success_rate_actor_path is None
            or metric_value > self.best_val_success_rate
        )
        if is_new_best:
            self._save_best_val_success_rate_checkpoint(metric_value)

        best_step = -1 if self.best_val_success_rate_step is None else int(self.best_val_success_rate_step)
        best_score = metric_value if self.best_val_success_rate is None else float(self.best_val_success_rate)
        metric_label = metric_name.replace("val/", "val_")
        return {
            f"checkpoint/best_{metric_label}": best_score,
            f"checkpoint/best_{metric_label}_step": best_step,
            f"checkpoint/is_best_{metric_label}": float(is_new_best),
        }


    def _save_controller_checkpoint_state(self, checkpoint_dir):
        """Persist controller RNG and TACA replay rows for future resumed runs."""
        import random

        state = {
            "format_version": 2,
            "global_step": self.global_steps,
            "taca_anchor_buffer": self.taca_anchor_buffer,
            "python_rng_state": random.getstate(),
            "numpy_rng_state": np.random.get_state(),
            "torch_cpu_rng_state": torch.get_rng_state(),
        }
        path = os.path.join(checkpoint_dir, "controller_state.pt")
        temporary = path + ".tmp"
        try:
            torch.save(state, temporary)
            os.replace(temporary, path)
        finally:
            if os.path.exists(temporary):
                os.remove(temporary)

    def _load_controller_checkpoint_state(self, checkpoint_dir):
        """Restore saved controller state; older checkpoints lack this state."""
        import random

        path = os.path.join(checkpoint_dir, "controller_state.pt")
        if not os.path.exists(path):
            print(
                "Warning: No controller_state.pt found; controller RNG and "
                "TACA replay buffer cannot be restored from this checkpoint."
            )
            return False
        state = torch.load(path, map_location="cpu", weights_only=False)
        version = state.get("format_version")
        if version not in (1, 2):
            raise ValueError("Unsupported controller checkpoint format")
        if state.get("global_step") != self.global_steps:
            raise ValueError("Controller checkpoint global_step mismatch")
        buffer = state["taca_anchor_buffer"]
        if not isinstance(buffer, list) or not all(isinstance(row, DataProto) for row in buffer):
            raise ValueError("Invalid TACA replay buffer in controller checkpoint")
        random.Random().setstate(state["python_rng_state"])
        np.random.RandomState().set_state(state["numpy_rng_state"])
        torch.Generator(device="cpu").set_state(state["torch_cpu_rng_state"])
        if version == 1 and buffer:
            print("Rebuilding legacy replay buffer using verified tool calls from new rollouts.")
        self.taca_anchor_buffer = buffer if version == 2 else []
        random.setstate(state["python_rng_state"])
        np.random.set_state(state["numpy_rng_state"])
        torch.set_rng_state(state["torch_cpu_rng_state"])
        return True


    def _save_training_state_checkpoint(
        self,
        checkpoint_dir: str,
        actor_remote_path: str = None,
        critic_remote_path: str = None,
        max_actor_ckpt_to_keep=None,
        max_critic_ckpt_to_keep=None,
        track_for_retention: bool = True,
    ):
        actor_local_path = os.path.join(checkpoint_dir, "actor")
        self.actor_rollout_wg.save_checkpoint(
            actor_local_path,
            actor_remote_path,
            self.global_steps,
            max_ckpt_to_keep=max_actor_ckpt_to_keep,
            track_for_retention=track_for_retention,
        )

        if self.use_critic:
            critic_local_path = os.path.join(checkpoint_dir, "critic")
            self.critic_wg.save_checkpoint(
                critic_local_path,
                critic_remote_path,
                self.global_steps,
                max_ckpt_to_keep=max_critic_ckpt_to_keep,
                track_for_retention=track_for_retention,
            )

        dataloader_local_path = os.path.join(checkpoint_dir, "data.pt")
        dataloader_state_dict = self.train_dataloader.state_dict()
        torch.save(dataloader_state_dict, dataloader_local_path)
        self._save_controller_checkpoint_state(checkpoint_dir)

    def _save_checkpoint(self):
        # path: given_path + `/global_step_{global_steps}` + `/actor`
        local_global_step_folder = os.path.join(self.config.trainer.default_local_dir, f"global_step_{self.global_steps}")

        print(f"local_global_step_folder: {local_global_step_folder}")
        actor_remote_path = None if self.config.trainer.default_hdfs_dir is None else os.path.join(self.config.trainer.default_hdfs_dir, f"global_step_{self.global_steps}", "actor")

        remove_previous_ckpt_in_save = self.config.trainer.get("remove_previous_ckpt_in_save", False)
        if remove_previous_ckpt_in_save:
            print("Warning: remove_previous_ckpt_in_save is deprecated," + " set max_actor_ckpt_to_keep=1 and max_critic_ckpt_to_keep=1 instead")
        max_actor_ckpt_to_keep = self.config.trainer.get("max_actor_ckpt_to_keep", None) if not remove_previous_ckpt_in_save else 1
        max_critic_ckpt_to_keep = self.config.trainer.get("max_critic_ckpt_to_keep", None) if not remove_previous_ckpt_in_save else 1
        critic_remote_path = None if self.config.trainer.default_hdfs_dir is None else os.path.join(self.config.trainer.default_hdfs_dir, f"global_step_{self.global_steps}", "critic")

        self._save_training_state_checkpoint(
            checkpoint_dir=local_global_step_folder,
            actor_remote_path=actor_remote_path,
            critic_remote_path=critic_remote_path,
            max_actor_ckpt_to_keep=max_actor_ckpt_to_keep,
            max_critic_ckpt_to_keep=max_critic_ckpt_to_keep,
            track_for_retention=True,
        )

        # latest checkpointed iteration tracker (for atomic usage)
        local_latest_checkpointed_iteration = os.path.join(self.config.trainer.default_local_dir, "latest_checkpointed_iteration.txt")
        with open(local_latest_checkpointed_iteration, "w") as f:
            f.write(str(self.global_steps))

    def _load_checkpoint(self):
        if self.config.trainer.resume_mode == "disable":
            return 0

        # load from hdfs
        if self.config.trainer.default_hdfs_dir is not None:
            raise NotImplementedError("load from hdfs is not implemented yet")
        else:
            checkpoint_folder = self.config.trainer.default_local_dir  # TODO: check path
            if not os.path.isabs(checkpoint_folder):
                working_dir = os.getcwd()
                checkpoint_folder = os.path.join(working_dir, checkpoint_folder)
            global_step_folder = find_latest_ckpt_path(checkpoint_folder)  # None if no latest

        # find global_step_folder
        if self.config.trainer.resume_mode == "auto":
            if global_step_folder is None:
                print("Training from scratch")
                return 0
        else:
            if self.config.trainer.resume_mode == "resume_path":
                assert isinstance(self.config.trainer.resume_from_path, str), "resume ckpt must be str type"
                assert "global_step_" in self.config.trainer.resume_from_path, "resume ckpt must specify the global_steps"
                global_step_folder = self.config.trainer.resume_from_path
                if not os.path.isabs(global_step_folder):
                    working_dir = os.getcwd()
                    global_step_folder = os.path.join(working_dir, global_step_folder)
        print(f"Load from checkpoint folder: {global_step_folder}")
        # set global step
        self.global_steps = int(global_step_folder.split("global_step_")[-1])

        print(f"Setting global step to {self.global_steps}")
        print(f"Resuming from {global_step_folder}")

        actor_path = os.path.join(global_step_folder, "actor")
        critic_path = os.path.join(global_step_folder, "critic")
        # load actor
        self.actor_rollout_wg.load_checkpoint(actor_path, del_local_after_load=self.config.trainer.del_local_ckpt_after_load)
        # load critic
        if self.use_critic:
            self.critic_wg.load_checkpoint(critic_path, del_local_after_load=self.config.trainer.del_local_ckpt_after_load)

        # load dataloader,
        # TODO: from remote not implemented yet
        dataloader_local_path = os.path.join(global_step_folder, "data.pt")
        if os.path.exists(dataloader_local_path):
            dataloader_state_dict = torch.load(dataloader_local_path, weights_only=False)
            self.train_dataloader.load_state_dict(dataloader_state_dict)
        else:
            print(f"Warning: No dataloader state found at {dataloader_local_path}, will start from scratch")

        self._load_controller_checkpoint_state(global_step_folder)

    def _balance_batch(self, batch: DataProto, metrics, logging_prefix="global_seqlen"):
        """Reorder the data on single controller such that each dp rank gets similar total tokens"""
        attention_mask = batch.batch["attention_mask"]
        batch_size = attention_mask.shape[0]
        global_seqlen_lst = batch.batch["attention_mask"].view(batch_size, -1).sum(-1).tolist()  # (train_batch_size,)
        world_size = self.actor_rollout_wg.world_size
        global_partition_lst = get_seqlen_balanced_partitions(global_seqlen_lst, k_partitions=world_size, equal_size=True)
        # reorder based on index. The data will be automatically equally partitioned by dispatch function
        global_idx = torch.tensor([j for partition in global_partition_lst for j in partition])
        batch.reorder(global_idx)
        global_balance_stats = log_seqlen_unbalance(seqlen_list=global_seqlen_lst, partitions=global_partition_lst, prefix=logging_prefix)
        metrics.update(global_balance_stats)

    def fit(self):
        """
        The training loop of PPO.
        The driver process only need to call the compute functions of the worker group through RPC
        to construct the PPO dataflow.
        The light-weight advantage computation is done on the driver process.
        """
        from omegaconf import OmegaConf

        from verl.utils.tracking import Tracking

        logger = Tracking(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
            default_backend=self.config.trainer.logger,
            config=OmegaConf.to_container(self.config, resolve=True),
        )

        self.global_steps = 0

        # load checkpoint before doing anything
        self._load_checkpoint()
        self._load_best_val_success_rate_checkpoint_state()

        # perform validation before training
        # currently, we only support validation using the reward_function.
        if self.val_reward_fn is not None and self.config.trainer.get("val_before_train", True):
            val_metrics = self._validate()
            val_metrics.update(self._maybe_save_best_val_success_rate_checkpoint(val_metrics))
            assert val_metrics, f"{val_metrics=}"
            pprint(f"Initial validation metrics: {val_metrics}")
            logger.log(data=val_metrics, step=self.global_steps)
            if self.config.trainer.get("val_only", False):
                return

        # add tqdm
        progress_bar = tqdm(total=self.total_training_steps, initial=self.global_steps, desc="Training Progress")

        # we start from step 1
        self.global_steps += 1
        last_val_metrics = None

        for epoch in range(self.config.trainer.total_epochs):
            for batch_dict in self.train_dataloader:
                metrics = {}
                timing_raw = {}
                batch: DataProto = DataProto.from_single_dict(batch_dict)

                # pop those keys for generation (only if they exist in batch)
                candidate_batch_keys = ["input_ids", "attention_mask", "position_ids"]
                batch_keys_to_pop = [k for k in candidate_batch_keys if k in batch.batch.keys()]
                non_tensor_batch_keys_to_pop = [k for k in ["raw_prompt_ids", "data_source"] if k in batch.non_tensor_batch]
                if "multi_modal_data" in batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.append("multi_modal_data")
                if "raw_prompt" in batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.append("raw_prompt")
                if "tools_kwargs" in batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.append("tools_kwargs")
                if "env_kwargs" in batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.append("env_kwargs")
                if "interaction_kwargs" in batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.append("interaction_kwargs")
                if "index" in batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.append("index")
                gen_batch = batch.pop(
                    batch_keys=batch_keys_to_pop,
                    non_tensor_batch_keys=non_tensor_batch_keys_to_pop,
                )

                is_last_step = self.global_steps >= self.total_training_steps

                with _timer("step", timing_raw):
                    # generate a batch
                    with _timer("gen", timing_raw):
                        # if not self.async_rollout_mode:
                        #     gen_batch_output = self.actor_rollout_wg.generate_sequences(gen_batch)
                        # else:
                        #     self.async_rollout_manager.wake_up()
                        #     gen_batch_output = self.async_rollout_manager.generate_sequences(gen_batch)
                        #     self.async_rollout_manager.sleep()

                        ################ agent-environment loop ###############
                        # Sync latest actor weights to vLLM server before generation
                        self.actor_rollout_wg.sync_to_rollout_mode()
                        generate_fn = _make_server_generate_fn(
                            self.async_rollout_manager,
                            self.config.actor_rollout_ref.rollout,
                            self.tokenizer,
                        )
                        gen_batch_output = self.traj_collector.multi_turn_loop(
                                                                gen_batch=gen_batch,
                                                                actor_rollout_wg=self.actor_rollout_wg,
                                                                envs=self.envs,
                                                                is_train=True,
                                                                generate_fn=generate_fn,
                                                                )
                        # Switch back to trainer mode after generation
                        self.actor_rollout_wg.sync_to_trainer_mode()
                    if self.config.algorithm.adv_estimator == AdvantageEstimator.REMAX:
                        with _timer("gen_max", timing_raw):
                            gen_baseline_batch = deepcopy(gen_batch)
                            gen_baseline_batch.meta_info["do_sample"] = False
                            gen_baseline_output = self.actor_rollout_wg.generate_sequences(gen_baseline_batch)

                            batch = batch.union(gen_baseline_output)
                            reward_baseline_tensor = self.reward_fn(batch)
                            reward_baseline_tensor = reward_baseline_tensor.sum(dim=-1)

                            batch.pop(batch_keys=list(gen_baseline_output.batch.keys()))

                            batch.batch["reward_baselines"] = reward_baseline_tensor

                            del gen_baseline_batch, gen_baseline_output

                    # batch.non_tensor_batch["uid"] = np.array([str(uuid.uuid4()) for _ in range(len(batch.batch))], dtype=object)
                    # # repeat to align with repeated responses in rollout
                    # batch = batch.repeat(repeat_times=self.config.actor_rollout_ref.rollout.n, interleave=True)
                    # batch = batch.union(gen_batch_output)
                    del batch
                    batch = gen_batch_output
                    
                    batch = adjust_batch(self.config, batch)

                    batch.batch["response_mask"] = compute_response_mask(batch).clone()
                    padding = batch.non_tensor_batch.get("is_rollout_padding")
                    if padding is not None:
                        batch.batch["response_mask"][padding] = 0
                        if "loss_mask" in batch.batch:
                            batch.batch["loss_mask"][padding] = 0
                    # balance the number of valid tokens on each dp rank.
                    # Note that this breaks the order of data inside the batch.
                    # Please take care when you implement group based adv computation such as GRPO and rloo
                    if self.config.trainer.balance_batch:
                        self._balance_batch(batch, metrics=metrics)

                    # compute global_valid tokens
                    batch.meta_info["global_token_num"] = torch.sum(batch.batch["attention_mask"], dim=-1).tolist()

                    with _timer("reward", timing_raw):
                        # compute reward model score
                        if self.use_rm:
                            reward_tensor = self.rm_wg.compute_rm_score(batch)
                            batch = batch.union(reward_tensor)

                        if self.config.reward_model.launch_reward_fn_async:
                            future_reward = compute_reward_async.remote(batch, self.config, self.tokenizer)
                        else:
                            reward_tensor, reward_extra_infos_dict = compute_reward(batch, self.reward_fn)

                    # recompute old_log_probs
                    with _timer("old_log_prob", timing_raw):
                        old_log_prob = self.actor_rollout_wg.compute_log_prob(batch)
                        entropys = old_log_prob.batch["entropys"]
                        response_masks = batch.batch["response_mask"]
                        loss_agg_mode = self.config.actor_rollout_ref.actor.loss_agg_mode
                        entropy_loss = agg_loss(loss_mat=entropys, loss_mask=response_masks, loss_agg_mode=loss_agg_mode)
                        old_log_prob_metrics = {"actor/entropy_loss": entropy_loss.detach().item()}
                        metrics.update(old_log_prob_metrics)
                        old_log_prob.batch.pop("entropys")
                        batch = batch.union(old_log_prob)

                        if "rollout_log_probs" in batch.batch.keys():
                            # TODO: we may want to add diff of probs too.
                            rollout_old_log_probs = batch.batch["rollout_log_probs"]
                            actor_old_log_probs = batch.batch["old_log_probs"]
                            attention_mask = batch.batch["attention_mask"]
                            responses = batch.batch["responses"]
                            response_length = responses.size(1)
                            response_mask = attention_mask[:, -response_length:]

                            rollout_probs = torch.exp(rollout_old_log_probs)
                            actor_probs = torch.exp(actor_old_log_probs)
                            rollout_probs_diff = torch.abs(rollout_probs - actor_probs)
                            rollout_probs_diff = torch.masked_select(rollout_probs_diff, response_mask.bool())
                            rollout_probs_diff_max = torch.max(rollout_probs_diff)
                            rollout_probs_diff_mean = torch.mean(rollout_probs_diff)
                            rollout_probs_diff_std = torch.std(rollout_probs_diff)
                            metrics.update(
                                {
                                    "training/rollout_probs_diff_max": rollout_probs_diff_max.detach().item(),
                                    "training/rollout_probs_diff_mean": rollout_probs_diff_mean.detach().item(),
                                    "training/rollout_probs_diff_std": rollout_probs_diff_std.detach().item(),
                                }
                            )

                    if self.use_reference_policy:
                        # compute reference log_prob
                        with _timer("ref", timing_raw):
                            if not self.ref_in_actor:
                                ref_log_prob = self.ref_policy_wg.compute_ref_log_prob(batch)
                            else:
                                ref_log_prob = self.actor_rollout_wg.compute_ref_log_prob(batch)
                            batch = batch.union(ref_log_prob)

                    # compute values
                    if self.use_critic:
                        with _timer("values", timing_raw):
                            values = self.critic_wg.compute_values(batch)
                            batch = batch.union(values)

                    with _timer("adv", timing_raw):
                        # we combine with rule-based rm
                        reward_extra_infos_dict: dict[str, list]
                        if self.config.reward_model.launch_reward_fn_async:
                            reward_tensor, reward_extra_infos_dict = ray.get(future_reward)
                        batch.batch["token_level_scores"] = reward_tensor

                        print(f"{list(reward_extra_infos_dict.keys())=}")
                        if reward_extra_infos_dict:
                            batch.non_tensor_batch.update({k: np.array(v) for k, v in reward_extra_infos_dict.items()})

                        # compute rewards. apply_invalid_action_penalty if available
                        if self.config.actor_rollout_ref.actor.get('use_invalid_action_penalty', True):
                            batch, invalid_metrics = apply_invalid_action_penalty(batch,
                                                                                  invalid_action_penalty_coef=self.config.actor_rollout_ref.actor.invalid_action_penalty_coef,
                                                                                  )
                            metrics.update(invalid_metrics)

                        # compute rewards. apply_kl_penalty if available
                        if self.config.algorithm.use_kl_in_reward:
                            batch, kl_metrics = apply_kl_penalty(batch, kl_ctrl=self.kl_ctrl_in_reward, kl_penalty=self.config.algorithm.kl_penalty, multi_turn=self.config.actor_rollout_ref.rollout.multi_turn.enable)
                            metrics.update(kl_metrics)
                        else:
                            batch.batch["token_level_rewards"] = batch.batch["token_level_scores"]

                        # compute advantages, executed on the driver process

                        norm_adv_by_std_in_grpo = self.config.algorithm.get("norm_adv_by_std_in_grpo", True)  # GRPO adv normalization factor
                        compute_mean_std_cross_steps = self.config.algorithm.get("compute_mean_std_cross_steps", True)  # GRPO/TACA multi-turn group-stats policy

                        batch = compute_advantage(
                            batch,
                            adv_estimator=self.config.algorithm.adv_estimator,
                            gamma=self.config.algorithm.gamma,
                            lam=self.config.algorithm.lam,
                            num_repeat=self.config.actor_rollout_ref.rollout.n,
                            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
                            compute_mean_std_cross_steps=compute_mean_std_cross_steps,
                            multi_turn=self.config.actor_rollout_ref.rollout.multi_turn.enable,
                            use_pf_ppo=self.config.algorithm.use_pf_ppo,
                            pf_ppo_reweight_method=self.config.algorithm.pf_ppo.reweight_method,
                            pf_ppo_weight_pow=self.config.algorithm.pf_ppo.weight_pow,
                            config=self.config.algorithm,
                            tokenizer=self.tokenizer,
                        )

                    # update critic
                    if self.use_critic:
                        with _timer("update_critic", timing_raw):
                            critic_output = self.critic_wg.update_critic(batch)
                        critic_output_metrics = reduce_metrics(critic_output.meta_info["metrics"])
                        metrics.update(critic_output_metrics)

                    # implement critic warmup
                    if self.config.trainer.critic_warmup <= self.global_steps:
                        # update actor
                        with _timer("update_actor", timing_raw):
                            batch.meta_info["multi_turn"] = self.config.actor_rollout_ref.rollout.multi_turn.enable
                            # For multi-turn, override response_mask with loss_mask so actor
                            # only computes gradients on assistant tokens, not tool responses
                            if self.config.actor_rollout_ref.rollout.multi_turn.enable and "loss_mask" in batch.batch:
                                response_length = batch.batch["responses"].size(1)
                                batch.batch["response_mask"] = batch.batch["loss_mask"][:, -response_length:]
                            batch.meta_info.setdefault("temperature", self.config.actor_rollout_ref.rollout.temperature)
                            replay = self._sample_taca_anchor_replay(batch, metrics)
                            if replay is None:
                                actor_output = self.actor_rollout_wg.update_actor(batch)
                            else:
                                actor_output = self.actor_rollout_wg.update_actor(batch, replay)
                        actor_output_metrics = reduce_metrics(actor_output.meta_info["metrics"])
                        metrics.update(actor_output_metrics)

                    # Log rollout generations if enabled
                    rollout_data_dir = self.config.trainer.get("rollout_data_dir", None)
                    if rollout_data_dir:
                        os.makedirs(rollout_data_dir, exist_ok=True)
                        with _timer("dump_rollout_generations", timing_raw):
                            print(batch.batch.keys())
                            torch.save(batch, os.path.join(rollout_data_dir, f"batch_{self.global_steps}.pt"))
                            inputs = self.tokenizer.batch_decode(batch.batch["prompts"], skip_special_tokens=True)
                            outputs = self.tokenizer.batch_decode(batch.batch["responses"], skip_special_tokens=True)
                            scores = batch.batch["token_level_scores"].sum(-1).cpu().tolist()
                            self._dump_generations(
                                inputs=inputs,
                                outputs=outputs,
                                scores=scores,
                                reward_extra_infos_dict=reward_extra_infos_dict,
                                dump_path=rollout_data_dir,
                            )

                    # validate
                    if self.val_reward_fn is not None and self.config.trainer.test_freq > 0 and (is_last_step or self.global_steps % self.config.trainer.test_freq == 0):
                        with _timer("testing", timing_raw):
                            val_metrics: dict = self._validate()
                            val_metrics.update(self._maybe_save_best_val_success_rate_checkpoint(val_metrics))
                            if is_last_step:
                                last_val_metrics = val_metrics
                        metrics.update(val_metrics)

                    if self.config.trainer.save_freq > 0 and (is_last_step or self.global_steps % self.config.trainer.save_freq == 0):
                        with _timer("save_checkpoint", timing_raw):
                            self._save_checkpoint()

                # training metrics
                metrics.update(
                    {
                        "training/global_step": self.global_steps,
                        "training/epoch": epoch,
                    }
                )
                # collect metrics
                padding = batch.non_tensor_batch.get("is_rollout_padding")
                metrics_batch = batch.select_idxs(~padding) if padding is not None else batch
                metrics.update(compute_data_metrics(batch=metrics_batch, use_critic=self.use_critic, tokenizer=self.tokenizer))
                metrics.update(compute_timing_metrics(batch=batch, timing_raw=timing_raw))
                # TODO: implement actual tflpo and theoretical tflpo
                n_gpus = self.resource_pool_manager.get_n_gpus()
                metrics.update(compute_throughout_metrics(batch=batch, timing_raw=timing_raw, n_gpus=n_gpus))

                # TODO: make a canonical logger that supports various backend
                logger.log(data=metrics, step=self.global_steps)

                progress_bar.update(1)
                self.global_steps += 1
                if is_last_step:
                    pprint(f"Final validation metrics: {last_val_metrics}")
                    progress_bar.close()
                    return
