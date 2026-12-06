# Copyright 2025 Nanyang Technological University (NTU), Singapore
# and the verl-agent (GiGPO) team.
#
# Copyright 2026 TMLR Group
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

from typing import Any, Dict, List, Tuple

from agent_system.environments.base import EnvironmentManagerBase, to_numpy
from agent_system.environments.prompts.informal_math_training import get_policy_training_prompt
from agent_system.memory import SimpleMemory


class InformalMathTrainingEnvironmentManager(EnvironmentManagerBase):
    """
    EnvironmentManager for InformalMathEnv.
    """
    def __init__(self, envs, projection_f, config):
        self.memory = SimpleMemory()
        super().__init__(envs, projection_f, config)

    def reset(self, kwargs) -> Tuple[Dict[str, Any], List[Dict]]:
        obs, infos = self.envs.reset(kwargs=kwargs)
        self.tasks = obs

        self.memory.reset(batch_size=len(obs))

        observations = {
            "text": self.build_text_obs(obs, init=True),
            "image": None,
            "anchor": obs.copy()
        }
        
        return observations, infos

    def step(self, text_actions: List[str]):
        actions, valids = self.projection_f(text_actions)
        next_obs, rewards, dones, infos = self.envs.step(actions, text_actions)
        self.memory.store({"text_obs": next_obs, "action": text_actions})

        next_observations = {
            "text": self.build_text_obs(next_obs),
            "image": None,
            "anchor": next_obs.copy()
        }
        
        for i, info in enumerate(infos):
            info["is_action_valid"] = to_numpy(valids[i])

        rewards = to_numpy(rewards)
        dones = to_numpy(dones)

        return next_observations, rewards, dones, infos

    def build_text_obs(
        self,
        text_obs: List[str],
        init: bool = False,
        verifier: bool = False
    ) -> List[str]:
        postprocess_text_obs: List[str] = []
        history_length = 0
        if hasattr(self.config, 'env') and hasattr(self.config.env, 'history_length'):
            history_length = self.config.env.history_length

        memory_ctx = None
        if not init and history_length > 0:
            memory_ctx, _ = self.memory.fetch(
                history_length,
                obs_key="text_obs",
                action_key="action"
            )
        elif not init:
            memory_ctx = ["" for _ in range(len(text_obs))]
        
        enable_python_code = self.config.env.informal_math_training.enable_python_code
        for i in range(len(text_obs)):
            if init:
                template = get_policy_training_prompt(use_history=False, max_steps=self.config.env.max_steps, enable_python_code=enable_python_code)
                obs_i = template.format(question=self.tasks[i])
            else:
                memory_entry = "" if not memory_ctx else memory_ctx[i]
                template = get_policy_training_prompt(use_history=True, max_steps=self.config.env.max_steps, enable_python_code=enable_python_code)
                obs_i = template.format(question=self.tasks[i], memory_context=memory_entry, step_count=len(self.memory[i]))
                    
            postprocess_text_obs.append(obs_i)
        return postprocess_text_obs


    def _process_batch(self, batch_idx, total_batch_list, total_infos, success):
        for i in reversed(range(len(total_batch_list[batch_idx]))):
            batch_item = total_batch_list[batch_idx][i]
            if batch_item['active_masks']:
                info = total_infos[batch_idx][i]
                won_value = float(info['won'])
                success['success_rate'].append(won_value)
                
                data_source = info.get("data_source")
                if data_source is None:
                    tool_infos = info.get("tool_infos")
                    if isinstance(tool_infos, dict):
                        data_source = tool_infos.get("data_source", "unknown")
                    else:
                        data_source = "unknown"
                success[f"{data_source}_success_rate"].append(won_value)
                return


def make_envs(config):
    from agent_system.environments.informal_math_training import (
        build_informal_math_training_envs,
        informal_math_training_projection,
    )

    if config.env.env_name.lower() != "informal_math_training":
        raise ValueError(f"Unsupported environment: {config.env.env_name}")
    group_n = config.env.rollout.n
    if not isinstance(group_n, int) or group_n < 1:
        raise ValueError("env.rollout.n must be a positive integer")
    envs = build_informal_math_training_envs(
        seed=config.env.seed, env_num=config.data.train_batch_size, group_n=group_n, is_train=True, env_config=config.env,
    )
    val_envs = build_informal_math_training_envs(
        seed=config.env.seed + 1000, env_num=config.data.val_batch_size, group_n=1, is_train=False, env_config=config.env,
    )
    return (
        InformalMathTrainingEnvironmentManager(envs, informal_math_training_projection, config),
        InformalMathTrainingEnvironmentManager(val_envs, informal_math_training_projection, config),
    )
