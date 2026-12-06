from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np
import torch
from omegaconf import OmegaConf

from agent_system.multi_turn_rollout.rollout_loop import TrajectoryCollector
from verl import DataProto
from verl.trainer.ppo.ray_trainer import RayPPOTrainer, compute_advantage


def math_turns():
    def turn(traj, called, mask):
        return dict(
            uid="same-question",
            traj_uid=traj,
            active_masks=True,
            step_tool_calling=called,
            responses=torch.tensor([1, 2, 3]),
            input_ids=torch.tensor([0, 1, 2, 3]),
            attention_mask=torch.ones(4, dtype=torch.long),
            position_ids=torch.arange(4),
            response_mask=torch.ones(3, dtype=torch.long),
            tool_token_mask=torch.tensor(mask, dtype=torch.bool),
        )

    rows = [
        [turn("a", True, [0, 1, 1]), turn("a", True, [0, 0, 0]), turn("a", False, [0, 0, 0])],
        [turn("b", True, [0, 1, 1]), turn("b", False, [0, 0, 0])],
    ]
    return TrajectoryCollector.gather_rollout_data(
        None, rows, np.array([1, 0]), np.array([3, 2]), {"success_rate": np.array([1, 0])},
        np.array(["a", "b"]), np.array([2, 1]), np.array([1, 1]),
    )


def controller():
    trainer = RayPPOTrainer.__new__(RayPPOTrainer)
    trainer.config = OmegaConf.create({"algorithm": {"taca": {"anchor_buffer_size": 512}}})
    trainer.taca_anchor_buffer = []
    trainer.global_steps = 7
    return trainer


class ReplayBufferTest(TestCase):
    def test_replay_uses_terminal_outcome_and_executed_tool_tokens(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        tmp_path = Path(temp.name)
        trainer = controller()
        batch = math_turns()
        np.testing.assert_array_equal(batch.non_tensor_batch["trajectory_answer_correct"], [1, 1, 1, 0, 0])
        batch = DataProto.concat([batch, batch[:1]])
        batch.non_tensor_batch["is_rollout_padding"] = np.array([False] * 5 + [True])
        metrics = {}
        trainer._refresh_taca_anchor_buffer(batch, metrics)
        assert metrics["taca_anchor/added_rows"] == 1
        assert metrics["taca_anchor/skipped_empty_mask"] == 1
        saved = trainer.taca_anchor_buffer[0].batch
        torch.testing.assert_close(saved["taca_anchor_mask"], torch.tensor([[False, True, True]]))
        torch.testing.assert_close(saved["input_ids"], batch.batch["input_ids"][:1])

        trainer._save_controller_checkpoint_state(tmp_path)
        rng_draw = np.random.random()
        resumed = controller()
        assert resumed._load_controller_checkpoint_state(tmp_path)
        assert np.random.random() == rng_draw
        torch.testing.assert_close(resumed.taca_anchor_buffer[0].batch["taca_anchor_mask"], saved["taca_anchor_mask"])

        path = tmp_path / "controller_state.pt"
        state = torch.load(path, weights_only=False, map_location="cpu")
        state["format_version"] = 1
        torch.save(state, path)
        assert resumed._load_controller_checkpoint_state(tmp_path)
        assert resumed.taca_anchor_buffer == []


    def test_padding_does_not_change_grpo_group_statistics(self):
        scores = torch.tensor([[0.], [1.], [1.]])
        batch = DataProto.from_dict(
            tensors={"responses": scores.long(), "token_level_rewards": scores, "response_mask": torch.ones_like(scores)},
            non_tensors={"uid": np.array(["p"] * 3), "traj_uid": np.array(["a", "b", "b"]),
                         "is_rollout_padding": np.array([False, False, True])},
        )
        expected = compute_advantage(batch.select_idxs([0, 1]), "grpo").batch["advantages"]
        actual = compute_advantage(batch, "grpo").batch["advantages"]
        torch.testing.assert_close(actual[:2], expected)
        assert actual[2].item() == 0
