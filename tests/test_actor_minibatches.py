"""Check the release actor's gradients against an unpartitioned token sum on CPU."""
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch
import torch.distributed as dist
from torch import nn

from verl import DataProto
from verl.trainer.ppo.ray_trainer import RayPPOTrainer
from verl.workers.actor.dp_actor import DataParallelPPOActor
from verl.workers.config.actor import FSDPActorConfig


def _rows(masks):
    mask = torch.tensor(masks)
    signals = torch.arange(1, mask.numel() + 1, dtype=torch.float32).reshape_as(mask)
    return DataProto.from_dict(
        {
            "responses": signals,
            "response_mask": mask,
            "input_ids": signals,
            "attention_mask": torch.ones_like(mask),
            "position_ids": torch.zeros_like(mask),
            "old_log_probs": torch.zeros_like(signals),
            "advantages": torch.ones_like(signals),
        },
        meta_info={"temperature": 1.0},
    )


def _scheduled_replay(batch, count):
    trainer = object.__new__(RayPPOTrainer)
    trainer.actor_rollout_wg = SimpleNamespace(world_size=2)
    actor = SimpleNamespace(ulysses_sequence_parallel_size=1, ppo_mini_batch_size=4, ppo_epochs=1)
    trainer.config = SimpleNamespace(actor_rollout_ref=SimpleNamespace(actor=actor, rollout=SimpleNamespace(n=1)))
    trainer._taca_anchor_enabled = lambda: True
    trainer._refresh_taca_anchor_buffer = lambda *_: None
    trainer._taca_config = lambda: SimpleNamespace(anchor_replay_batch_size=32, anchor_coef=0.05)
    rows = _rows([([1] * (i % 3 + 1) + [0] * (2 - i % 3)) for i in range(max(count, 1))])
    rows.batch["taca_anchor_mask"] = rows.batch["response_mask"]
    trainer.taca_anchor_buffer = rows[:count].split(1) if count else []
    np.random.seed(42)
    return trainer._sample_taca_anchor_replay(batch, {})


def _check_rank(rank, rendezvous):
    dist.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=60)
    )
    try:
        batch = _rows([[1, 0, 0], [1, 1, 1], [1, 1, 0], [0, 0, 0], [0, 0, 0], [1, 0, 0]])
        batch.batch["attention_mask"][3:5, 1:] = 0
        shards = batch.chunk(2)
        for count in (0, 1, 3):
            replay = _scheduled_replay(batch, count)
            replay_shards = replay.chunk(2) if replay is not None else []
            if replay is not None:
                valid_rows = replay.batch["taca_anchor_mask"].any(-1)
                assert valid_rows.sum().item() == count
                assert len(set(replay.batch["responses"][valid_rows, 0].tolist())) == count
            for micro_size, dynamic in ((1, False), (2, False), (2, True)):
                actor = object.__new__(DataParallelPPOActor)
                actor.config = FSDPActorConfig(
                    rollout_n=1, ppo_mini_batch_size=2, ppo_micro_batch_size_per_gpu=micro_size,
                    calculate_entropy=True, entropy_coeff=0.0, use_dynamic_bsz=dynamic,
                    ppo_max_token_len_per_gpu=3,
                )
                actor.use_prefix_grouper = False
                actor.ulysses_sequence_parallel_size = 1
                actor.scaler = None
                model = nn.Linear(1, 1, bias=False)
                nn.init.zeros_(model.weight)
                actor.actor_module = nn.parallel.DistributedDataParallel(model)
                actor.actor_optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
                gradients = []

                def forward(inputs, **kwargs):
                    values = inputs["responses"].unsqueeze(-1)
                    return {"log_probs": actor.actor_module(values).squeeze(-1), "entropys": inputs["responses"]}

                def step():
                    gradient = model.weight.grad.detach().clone()
                    gradients.append(gradient.item())
                    actor.actor_optimizer.step()
                    return gradient.norm()

                actor._forward_micro_batch = forward
                actor._optimizer_step = step
                with patch("verl.workers.actor.dp_actor.get_device_id", return_value="cpu"), patch(
                    "verl.utils.profiler.performance._get_current_mem_info", return_value=("0",) * 4
                ):
                    metrics = actor.update_policy(shards[rank], replay_shards[rank] if replay_shards else None)

                losses = torch.tensor([metrics["actor/pg_loss"], metrics["actor/entropy"]])
                dist.all_reduce(losses)
                losses /= dist.get_world_size()
                torch.testing.assert_close(losses[0], torch.tensor(-1.0))

                expected = []
                entropies = []
                offset = 0
                for update in range(2):
                    data = DataProto.concat([shard[2 * update : 2 * update + 2] for shard in shards])
                    pg_mask = data.batch["response_mask"].bool()
                    entropies.append(data.batch["responses"][pg_mask].mean())
                    grad = -entropies[-1]
                    if replay is not None:
                        size = replay.meta_info["rows_per_step"][update]
                        if size:
                            anchor = DataProto.concat([shard[offset : offset + size] for shard in replay_shards])
                            anchor_mask = anchor.batch["taca_anchor_mask"].bool()
                            grad -= 0.05 * anchor.batch["responses"][anchor_mask].mean()
                        offset += size
                    expected.append(grad.item())
                torch.testing.assert_close(torch.tensor(gradients), torch.tensor(expected))
                torch.testing.assert_close(losses[1], torch.stack(entropies).mean())
    finally:
        dist.destroy_process_group()


class TestDistributedActor(TestCase):
    def test_rollout_budget(self):
        replay = _scheduled_replay(_rows([[1]] * 40), 64)
        shards = replay.chunk(2)
        counts = []
        offset = 0
        for size in replay.meta_info["rows_per_step"]:
            counts.append(sum(shard.batch["taca_anchor_mask"][offset:offset + size].any(-1).sum().item()
                              for shard in shards))
            offset += size
        self.assertEqual(sorted(counts), [3] * 8 + [4] * 2)
        selected = replay.batch["taca_anchor_mask"].any(-1)
        self.assertEqual(len(set(replay.batch["responses"][selected, 0].tolist())), 32)

    def test_joint_gradient(self):
        with TemporaryDirectory() as directory:
            rendezvous = (Path(directory) / "gloo").as_uri()
            torch.multiprocessing.spawn(_check_rank, args=(rendezvous,), nprocs=2)
