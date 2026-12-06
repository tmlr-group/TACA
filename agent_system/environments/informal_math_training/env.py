from agent_system.environments.informal_math_training.base_text_env import BaseTextEnv, BaseTextEnvStepOutput, ConversationType
from typing import Any
from agent_system.environments.informal_math_training.utils.math_verify import compute_score
from tools.manager import InformalMathToolGroup
from typing import Dict, Optional, Tuple
from omegaconf import DictConfig

from agent_system.environments.informal_math_training.projection import parse_math_action

_TOOL_OBS_CHAR_LIMIT = 4000
_TOOL_OBS_TRUNCATION_MARKER = "\n...[truncated due to length]..."


def _truncate_tool_text(text: str, limit: int = _TOOL_OBS_CHAR_LIMIT) -> str:
    if not isinstance(text, str) or len(text) <= limit:
        return text
    head = limit - len(_TOOL_OBS_TRUNCATION_MARKER)
    if head <= 0:
        return text[:limit]
    return text[:head] + _TOOL_OBS_TRUNCATION_MARKER

class InformalMathTrainingEnv(BaseTextEnv):
    """
    Environment for Informal Math tasks.
    """

    def __init__(self, env_config: DictConfig):
        super().__init__()
        
        tool_config = {
            "enable_python_code": getattr(env_config, "enable_python_code", True),
            "python_code_timeout": getattr(env_config, "python_code_timeout", 30),
        }
        
        self.tool_group = InformalMathToolGroup(
            log_requests=getattr(env_config, "log_requests", False),
            tool_config=tool_config,
        )
        self.init_tool_groups([self.tool_group])

    def reset(self, extras: Optional[Dict[str, Any]] = None) -> None:
        extras = extras or {}
        for key in ["question", "ground_truth"]:
            assert key in extras, f"{key} is required in extras field"

        self.question = extras["question"]
        self.ground_truth = extras["ground_truth"]
        self.max_steps = extras.get("max_steps", 3)
        self.data_source = extras.get("data_source", "unknown")

        self.chat_history: ConversationType = []
        self.done = False
        self.turns = 0
        self._score_list = []

    def _get_reward(self, done: bool, text_actions: str = "") -> Tuple[float, bool]:
        if done:
            chat_history_str = "".join([item["text_actions"] for item in self.chat_history])
            solution_str = chat_history_str

            score = compute_score(solution_str=solution_str, ground_truth=self.ground_truth)
            answer_correct = score > 0
            return score, answer_correct
        else:
            return 0.0, False
    
    
    def step(self, action: str, text_actions: str) -> BaseTextEnvStepOutput:
        self.turns += 1
        raw_action = text_actions if isinstance(text_actions, str) else action
        self.chat_history.append({"role": "assistant", "content": action, "text_actions": raw_action})
        selected, _ = parse_math_action(raw_action)
        self.done = self.turns >= self.max_steps or selected is None or selected.name != "python_code"
        reward, answer_correct = self._get_reward(self.done, raw_action)
        metadata = {"data_source": self.data_source, "tool_calling": False, "answer_correct": answer_correct}
        observations = []
        if self.done:
            if selected is not None and selected.name == "answer":
                metadata["answer_opening_span"] = (selected.start, selected.opening_end)
        else:
            output = super()._execute_tool("InformalMathToolGroup", "python_code", {"code": selected.content})
            metadata.update(
                tool_calling=True,
                tool_group="InformalMathToolGroup",
                tool_name="python_code",
                tool_input=selected.content,
                call_ok=output.get("score", 0) == 1,
                tool_span=(selected.start, selected.end),
                tool_opening_span=(selected.start, selected.opening_end),
            )
            observation = "\n<tool_response>" + _truncate_tool_text(output.get("text_result", "")) + "</tool_response>\n"
            message = {"role": "user", "content": observation, "text_actions": raw_action}
            observations.append(message)
            self.chat_history.append(message)

        return BaseTextEnvStepOutput(
            observations=observations, reward=reward, done=self.done, metadata=metadata, postprocessed_action=action
        )
