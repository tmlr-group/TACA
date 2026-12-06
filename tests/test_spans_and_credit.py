import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
import torch

from agent_system.environments.informal_math_training.env import InformalMathTrainingEnv
from agent_system.environments.informal_math_training.base_text_env import BaseTextEnv
from agent_system.environments.informal_math_training.projection import informal_math_training_projection
from verl.trainer.ppo.action_tag_masks import build_action_tag_masks
from verl.trainer.ppo.core_algos import compute_taca_outcome_advantage


class PieceTokenizer:
    """A valid generated tokenization with tokens straddling protocol boundaries."""

    all_special_ids = [0]
    is_fast = False

    def __init__(self, pieces):
        self.pieces = dict(enumerate([""] + pieces))

    def decode(self, ids, **kwargs):
        return "".join(self.pieces[i] for i in ids)


def run_turn(pieces, max_steps=3):
    tokenizer = PieceTokenizer(pieces)
    ids = torch.arange(len(pieces) + 1).unsqueeze(0)
    text = tokenizer.decode(ids[0].tolist())
    env = InformalMathTrainingEnv.__new__(InformalMathTrainingEnv)
    env.turns, env.max_steps, env.chat_history, env.data_source = 0, max_steps, [], "test"
    env._get_reward = lambda done, text: (0, False)
    executed = []

    def execute(self, group, tool, inputs):
        executed.append(inputs["code"])
        return {"text_result": "ok", "score": 1}

    projected, _ = informal_math_training_projection([text])
    with patch.object(BaseTextEnv, "_execute_tool", execute):
        out = env.step(projected[0], text)
    masks = build_action_tag_masks(ids, [text], [{"tool_infos": out["metadata"]}], tokenizer)
    return executed, [tokenizer.decode(ids[mask].tolist()) for mask in masks]


class ActionCreditTest(unittest.TestCase):
    def test_selected_call_is_used_for_execution_and_training(self):
        thought = "<think>Maybe <python_code>wrong()</python_code>?</think>"
        pieces = [thought, "<", "py", "thon_code", ">", "print(42)", "</python_code>"]
        executed, masks = run_turn(pieces)
        assert executed == ["print(42)"]
        assert masks == ["<python_code>print(42)</python_code>", "<python_code>", ""]
        assert run_turn(pieces, max_steps=1) == ([], ["", "", ""])


    def test_direct_marker_and_indivisible_boundary_tokens(self):
        thought = "<think>A literal <answer> inside reasoning</think>"
        _, masks = run_turn([thought, "<", "answer", ">", "4", "2", "</answer>"])
        assert masks == ["", "", "<answer>"]
        _, masks = run_turn([thought[:-1], "><", "answer", ">4", "2", "</answer>"])
        assert masks == ["", "", "answer"]
        for pieces in [["42"], ["<think>consider <python_code>f()</python_code>"], ["<answer>42"]]:
            assert run_turn(pieces) == ([], ["", "", ""])


    def test_quoted_boxed_answers_and_tool_responses(self):
        thought = r"<think>Imagine <answer>\boxed{7}</answer> or <tool_response>7</tool_response>.</think>"
        pieces = [thought, "<python_code>", "print(3)", "</python_code>"]
        assert run_turn(pieces)[0] == ["print(3)"]
        assert run_turn([thought[len("<think>"):], *pieces[1:]])[0] == ["print(3)"]
        assert run_turn([r"\boxed{3}"]) == ([], ["", "", ""])

    def test_lift_uses_one_token_weighted_offset_for_openings_and_contents(self):
        tool = torch.tensor([[0, 1, 1, 1, 1], [0, 1, 1, 0, 0]], dtype=torch.bool)
        opening = torch.zeros_like(tool)
        opening[:, 1] = True
        cfg = SimpleNamespace(taca=SimpleNamespace(enable_gic=False, enable_realized_debias=False))
        args = dict(token_level_rewards=torch.tensor([[0.], [1.]]), response_mask=torch.ones_like(tool),
                    index=np.array(["g", "g"]), traj_index=np.array(["0", "1"]), step_tool_calling=np.ones(2),
                    tool_token_mask=tool, tool_decision_mask=opening, direct_decision_mask=torch.zeros_like(tool),
                    config=cfg)
        base, _ = compute_taca_outcome_advantage(**args)
        cfg.taca.enable_realized_debias = True
        adjusted, _ = compute_taca_outcome_advantage(**args)
        expected_lift = -base[tool].mean()
        assert expected_lift > 0
        torch.testing.assert_close(adjusted, base + expected_lift * tool)
        torch.testing.assert_close(adjusted[tool].mean(), torch.tensor(0.))

    def test_one_prompt_lift_and_trajectory_level_contrast(self):
        group = np.array(["a", "a", "a", "b"])
        trajectory = np.array(["failed", "failed", "correct", "single"])
        scores = torch.tensor([[0.], [0.], [1.], [0.]])
        response = torch.ones(4, 5)
        tools = torch.zeros_like(response, dtype=torch.bool)
        tools[0, 1:5] = True
        tools[3, 2:5] = True
        openings = torch.zeros_like(tools)
        openings[0, 1] = openings[3, 2] = True
        answers = torch.zeros_like(tools)
        answers[1:3, 1] = True
        cfg = SimpleNamespace(taca=SimpleNamespace(lambda_gic=1, gic_shrinkage=0))
        args = dict(token_level_rewards=scores, response_mask=response, index=group,
                    traj_index=trajectory, step_tool_calling=np.array([1, 0, 0, 1]),
                    tool_token_mask=tools, tool_decision_mask=openings, direct_decision_mask=answers, config=cfg)
        cfg.taca.enable_realized_debias = cfg.taca.enable_gic = False
        base, _ = compute_taca_outcome_advantage(**args)
        cfg.taca.enable_realized_debias = True
        lifted, _ = compute_taca_outcome_advantage(**args)
        assert torch.equal(lifted[~tools], base[~tools])
        assert torch.allclose(lifted[0, 1:], torch.zeros(4))
        cfg.taca.enable_gic = True
        corrected, _ = compute_taca_outcome_advantage(**args)
        adjustment = torch.zeros_like(response)
        adjustment[0, 1] = -1
        adjustment[2, 1] = 1
        assert torch.allclose(corrected - lifted, adjustment)


if __name__ == '__main__':
    unittest.main()
