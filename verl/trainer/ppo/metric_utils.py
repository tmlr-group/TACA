# Copyright 2024 Bytedance Ltd. and/or its affiliates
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
Metrics related to the PPO trainer.
"""

from collections import defaultdict
from functools import partial
from typing import Any, Callable

import numpy as np
import torch

import verl.utils.torch_functional as verl_F
from verl import DataProto
from verl.utils.import_utils import deprecated

def _compute_tool_metrics(batch: DataProto, response_mask: torch.Tensor, tokenizer) -> dict[str, float]:
    """Tool-centric metrics for multi-turn GRPO.

    The baseline used in the paper is turn-level:
    - one batch row corresponds to one generated turn,
    - trajectory reward is replicated to every turn,
    - GRPO statistics are computed across turns,
    - policy loss is reduced over turn tokens.

    Accordingly, the main diagnostics below are computed at the turn level.
    """
    metrics: dict[str, float] = {}

    if "traj_uid" not in batch.non_tensor_batch:
        return metrics

    traj_uids = batch.non_tensor_batch["traj_uid"]
    unique_uids, first_idx = np.unique(traj_uids, return_index=True)

    uid_to_rows: dict[Any, list[int]] = defaultdict(list)
    uid_to_traj_idx: dict[Any, int] = {}
    for row_i, u in enumerate(traj_uids):
        uid_to_rows[u].append(row_i)
    for traj_i, u in enumerate(unique_uids):
        uid_to_traj_idx[u] = traj_i

    episode_rewards = batch.non_tensor_batch.get("episode_rewards")
    tool_callings = batch.non_tensor_batch.get("tool_callings")
    tool_success = batch.non_tensor_batch.get("tool_success_counts")
    episode_lengths = batch.non_tensor_batch.get("episode_lengths")
    if episode_rewards is None or tool_callings is None:
        return metrics

    ep_r = np.asarray(episode_rewards[first_idx], dtype=np.float32)
    tc = np.asarray(tool_callings[first_idx], dtype=np.float32)
    correct = (ep_r > 0).astype(np.float32)
    used_tool = (tc > 0).astype(np.float32)

    pp = float(((used_tool == 1) & (correct == 1)).mean())
    pm = float(((used_tool == 1) & (correct == 0)).mean())
    mp = float(((used_tool == 0) & (correct == 1)).mean())
    mm = float(((used_tool == 0) & (correct == 0)).mean())

    metrics["cell/pp_tool_correct"] = pp
    metrics["cell/pm_tool_incorrect"] = pm
    metrics["cell/mp_notool_correct"] = mp
    metrics["cell/mm_notool_incorrect"] = mm
    assert abs(pp + pm + mp + mm - 1.0) < 1e-5, f"2x2 cells do not sum to 1: {pp + pm + mp + mm}"

    n_tool = used_tool.sum()
    n_notool = (1 - used_tool).sum()
    metrics["acc/tool_used"] = float((correct[used_tool == 1]).mean()) if n_tool > 0 else 0.0
    metrics["acc/no_tool"] = float((correct[used_tool == 0]).mean()) if n_notool > 0 else 0.0
    metrics["tool/traj_rate"] = float(used_tool.mean())
    metrics["tool/calls_per_traj_mean"] = float(tc.mean())

    # (1) within-group tool lift -- de-confounded "causal" contrast of tool use.
    # The global acc/tool_used - acc/no_tool gap is confounded by problem difficulty
    # (easy problems get solved tool-free). Contrasting tool vs no-tool *within the same
    # prompt group* removes that confound. lift -> 0 / negative means the policy is being
    # rewarded for tool calls that do not help on the very same problem: the precursor to
    # ritualistic tool use and the negative-credit pathology in ctool/case_turn_tok.
    prompt_uids = batch.non_tensor_batch.get("uid")
    if prompt_uids is not None:
        traj_prompt = np.asarray(prompt_uids)[first_idx]  # aligned with unique_uids / correct
        grp_tool: dict[Any, list[float]] = defaultdict(list)
        grp_notool: dict[Any, list[float]] = defaultdict(list)
        for k in range(len(unique_uids)):
            g = traj_prompt[k]
            (grp_tool if used_tool[k] == 1 else grp_notool)[g].append(float(correct[k]))
        all_groups = set(grp_tool) | set(grp_notool)
        lifts = [
            float(np.mean(grp_tool[g]) - np.mean(grp_notool[g]))
            for g in all_groups
            if grp_tool.get(g) and grp_notool.get(g)
        ]
        if lifts:
            metrics["tool/lift_in_group"] = float(np.mean(lifts))
            metrics["tool/lift_group_coverage"] = len(lifts) / max(len(all_groups), 1)

    if tool_success is not None:
        ts = np.asarray(tool_success[first_idx], dtype=np.float32)
        total_calls = tc.sum()
        metrics["tool/call_success_rate"] = float(ts.sum() / total_calls) if total_calls > 0 else 0.0

    if episode_lengths is not None:
        el = np.asarray(episode_lengths[first_idx], dtype=np.float32)
        if (correct == 1).any():
            mean_turns_correct = float(el[correct == 1].mean())
            metrics["turns/traj_correct"] = mean_turns_correct
            metrics["length/traj_correct"] = mean_turns_correct
        if (correct == 0).any():
            mean_turns_incorrect = float(el[correct == 0].mean())
            metrics["turns/traj_incorrect"] = mean_turns_incorrect
            metrics["length/traj_incorrect"] = mean_turns_incorrect

    if "tool_token_mask" not in batch.batch or "tool_decision_mask" not in batch.batch:
        return metrics

    responses = batch.batch["responses"]
    tool_mask = batch.batch["tool_token_mask"] & response_mask.bool()
    decision_mask = batch.batch["tool_decision_mask"] & response_mask.bool()
    start_mask = decision_mask & (decision_mask.long().cumsum(-1) == 1)

    per_row_m = (tool_mask * response_mask.float()).sum(-1)
    per_row_n = response_mask.float().sum(-1)
    per_row_m_np = per_row_m.detach().cpu().numpy()
    per_row_n_np = per_row_n.detach().cpu().numpy()

    n_traj = len(unique_uids)
    m_i = np.zeros(n_traj, dtype=np.float32)
    n_i = np.zeros(n_traj, dtype=np.float32)
    for ui, u in enumerate(unique_uids):
        rows = uid_to_rows[u]
        m_i[ui] = per_row_m_np[rows].sum()
        n_i[ui] = per_row_n_np[rows].sum()
    q_i = np.zeros_like(m_i, dtype=np.float32)
    valid_traj = n_i > 0
    q_i[valid_traj] = m_i[valid_traj] / np.maximum(n_i[valid_traj], 1.0)

    traj_pos = valid_traj & (correct == 1)
    traj_neg = valid_traj & (correct == 0)
    if traj_pos.any() and traj_neg.any():
        q_plus = float(q_i[traj_pos].mean())
        q_minus = float(q_i[traj_neg].mean())
        m_plus = float(m_i[traj_pos].mean())
        m_minus = float(m_i[traj_neg].mean())
        metrics["tool/q_plus"] = q_plus
        metrics["tool/q_minus"] = q_minus
        metrics["tool/q_gap"] = q_plus - q_minus
        metrics["tool/m_plus"] = m_plus
        metrics["tool/m_minus"] = m_minus
        metrics["tool/m_gap"] = m_plus - m_minus

    row_traj_idx = np.asarray([uid_to_traj_idx[u] for u in traj_uids], dtype=np.int64)
    row_correct = correct[row_traj_idx]
    valid_rows = per_row_n_np > 0
    q_turn = np.zeros_like(per_row_m_np, dtype=np.float32)
    q_turn[valid_rows] = per_row_m_np[valid_rows] / np.maximum(per_row_n_np[valid_rows], 1.0)

    pos_rows = valid_rows & (row_correct == 1)
    neg_rows = valid_rows & (row_correct == 0)
    if pos_rows.any() and neg_rows.any():
        q_turn_plus = float(q_turn[pos_rows].mean())
        q_turn_minus = float(q_turn[neg_rows].mean())
        m_turn_plus = float(per_row_m_np[pos_rows].mean())
        m_turn_minus = float(per_row_m_np[neg_rows].mean())
        metrics["tool/q_turn_plus"] = q_turn_plus
        metrics["tool/q_turn_minus"] = q_turn_minus
        metrics["tool/q_turn_gap"] = q_turn_plus - q_turn_minus
        metrics["tool/m_turn_plus"] = m_turn_plus
        metrics["tool/m_turn_minus"] = m_turn_minus
        metrics["tool/m_turn_gap"] = m_turn_plus - m_turn_minus

    adv = batch.batch.get("advantages")
    if adv is not None:
        per_row_adv_sum = (adv * response_mask.float()).sum(-1).detach().cpu().numpy()
        a_turn = np.zeros_like(per_row_adv_sum, dtype=np.float32)
        a_turn[valid_rows] = per_row_adv_sum[valid_rows] / np.maximum(per_row_n_np[valid_rows], 1.0)

        a_i = np.zeros(n_traj, dtype=np.float32)
        for ui, u in enumerate(unique_uids):
            rows = uid_to_rows[u]
            denom = per_row_n_np[rows].sum()
            if denom > 0:
                a_i[ui] = per_row_adv_sum[rows].sum() / denom

        G = float(n_traj)
        N_traj = float(n_i.sum())
        M = float(valid_rows.sum())
        N_turn = float(per_row_n_np[valid_rows].sum())
        if G > 0:
            c_a = float((q_i * a_i).mean())
            metrics["ctool/case_a_traj_unit"] = c_a
            metrics["ctool/sign_a"] = float(np.sign(c_a))
        if N_traj > 0:
            c_b = float((m_i * a_i).sum() / N_traj)
            metrics["ctool/case_b_traj_tok"] = c_b
            metrics["ctool/sign_b"] = float(np.sign(c_b))
        if M > 0:
            c_turn_unit = float((q_turn[valid_rows] * a_turn[valid_rows]).mean())
            metrics["ctool/case_turn_unit"] = c_turn_unit
            metrics["ctool/sign_turn_unit"] = float(np.sign(c_turn_unit))
        if N_turn > 0:
            c_turn_tok = float((per_row_m_np[valid_rows] * a_turn[valid_rows]).sum() / N_turn)
            metrics["ctool/case_turn_tok"] = c_turn_tok
            metrics["ctool/sign_turn_tok"] = float(np.sign(c_turn_tok))

        resp_f = response_mask.float()
        tool_tok_mask = tool_mask * resp_f
        nontool_tok_mask = (~tool_mask) * resp_f
        tool_tok_sum = tool_tok_mask.sum()
        nontool_tok_sum = nontool_tok_mask.sum()
        if tool_tok_sum > 0:
            tool_adv = (adv * tool_tok_mask).sum() / tool_tok_sum
            tool_adv_sq = ((adv ** 2) * tool_tok_mask).sum() / tool_tok_sum
            metrics["adv/tool_tokens_mean"] = float(tool_adv.detach().item())
            metrics["adv/tool_tokens_std"] = float(torch.sqrt(torch.clamp(tool_adv_sq - tool_adv ** 2, min=0.0)).detach().item())
        if nontool_tok_sum > 0:
            nt_adv = (adv * nontool_tok_mask).sum() / nontool_tok_sum
            nt_adv_sq = ((adv ** 2) * nontool_tok_mask).sum() / nontool_tok_sum
            metrics["adv/nontool_tokens_mean"] = float(nt_adv.detach().item())
            metrics["adv/nontool_tokens_std"] = float(torch.sqrt(torch.clamp(nt_adv_sq - nt_adv ** 2, min=0.0)).detach().item())

    if "old_log_probs" in batch.batch:
        start_f = start_mask * response_mask.float()
        denom = start_f.sum()
        if denom > 0:
            old_lp = batch.batch["old_log_probs"]
            mean_lp = (old_lp * start_f).sum() / denom
            metrics["tool/logprob_at_call_positions"] = float(mean_lp.detach().item())
            if "ref_log_prob" in batch.batch:
                ref_lp = batch.batch["ref_log_prob"]
                mean_ref = (ref_lp * start_f).sum() / denom
                metrics["tool/logprob_delta_vs_ref"] = float((mean_lp - mean_ref).detach().item())

    # ----- "calling vs using vs adapting" decoupling diagnostics -----
    # Reuse the already-built tool_mask. These catch agentic collapse modes invisible to
    # presence-only metrics (traj_rate, calls_per_traj): the tool stops mattering even as
    # it keeps being called.
    responses_np = responses.detach().cpu().numpy()
    tool_mask_np = (tool_mask.detach().cpu().numpy() > 0)
    n_rows = len(traj_uids)

    # (3) tool-call template collapse -- diversity of the actual action content, not the
    # whole response. The reasoning text can stay varied while the emitted code freezes to
    # a single skeleton; gen/unique_response_ratio cannot see that, this can.
    row_sig: dict[int, int] = {}
    for i in range(n_rows):
        ttoks = responses_np[i][tool_mask_np[i]].tolist()
        if ttoks:
            row_sig[i] = hash(tuple(ttoks))
    if row_sig:
        sigs = list(row_sig.values())
        metrics["tool/action_distinct_batch"] = len(set(sigs)) / len(sigs)
        if prompt_uids is not None:
            row_prompt = np.asarray(prompt_uids)
            grp_sigs: dict[Any, list[int]] = defaultdict(list)
            for i, s in row_sig.items():
                grp_sigs[row_prompt[i]].append(s)
            ratios = [len(set(v)) / len(v) for v in grp_sigs.values() if v]
            if ratios:
                metrics["tool/action_distinct_in_group"] = float(np.mean(ratios))

    # (2) tool information gain -- drop in NL-token surprise across the observation boundary.
    # For a turn that issues a tool call, compare the model's mean (-log p) on its
    # natural-language (non-tool) tokens against the same on the *next* turn (after it has
    # seen the tool result). Positive = the observation reduced the model's uncertainty
    # about what to write. Dissociates calling from using: collapse keeps traj_rate high
    # while info_gain -> 0. Caveat: (-log p) is the model's own confidence and later turns
    # carry more context, so the correct-vs-incorrect gap is more diagnostic than the level.
    if "old_log_probs" in batch.batch:
        old_lp_np = batch.batch["old_log_probs"].detach().cpu().numpy()
        rmask_np = (response_mask.detach().cpu().numpy() > 0)
        nl_mask_np = rmask_np & (~tool_mask_np)  # natural-language response tokens
        nl_surprise = np.full(n_rows, np.nan, dtype=np.float64)
        for i in range(n_rows):
            m = nl_mask_np[i]
            if m.any():
                nl_surprise[i] = float(-old_lp_np[i][m].mean())

        step_call = batch.non_tensor_batch.get("step_tool_calling")
        had_call = (np.asarray(step_call, dtype=np.float32) > 0) if step_call is not None else (tool_mask_np.sum(-1) > 0)
        step_idx = batch.non_tensor_batch.get("step_index")

        # Adjacent-turn NL-surprise drops, split by whether turn `a` issued a tool call.
        # In a multi-turn / memory setting the next turn is conditioned on *more* context
        # (prior reasoning + the tool observation), so its surprise is lower regardless of
        # whether the tool helped -- the raw drop conflates tool information with generic
        # context growth. Non-tool transitions measure that generic growth (baseline);
        # subtracting it isolates the tool-attributable information gain.
        tool_drops, tool_drops_c, tool_drops_i, base_drops = [], [], [], []
        for u, rows in uid_to_rows.items():
            rs = sorted(rows, key=lambda r: int(step_idx[r])) if step_idx is not None else sorted(rows)
            traj_is_correct = correct[uid_to_traj_idx[u]] == 1
            for a, b in zip(rs[:-1], rs[1:]):
                if np.isnan(nl_surprise[a]) or np.isnan(nl_surprise[b]):
                    continue
                drop = nl_surprise[a] - nl_surprise[b]
                if had_call[a]:
                    tool_drops.append(drop)
                    (tool_drops_c if traj_is_correct else tool_drops_i).append(drop)
                else:
                    base_drops.append(drop)
        if tool_drops:
            metrics["tool/info_gain_tool"] = float(np.mean(tool_drops))
        if base_drops:
            metrics["tool/info_gain_baseline"] = float(np.mean(base_drops))
        # Primary signal: tool-attributable drop net of generic context growth.
        if tool_drops and base_drops:
            metrics["tool/info_gain_adjusted"] = float(np.mean(tool_drops) - np.mean(base_drops))
        if tool_drops_c and tool_drops_i:
            metrics["tool/info_gain_correct"] = float(np.mean(tool_drops_c))
            metrics["tool/info_gain_incorrect"] = float(np.mean(tool_drops_i))
            metrics["tool/info_gain_gap"] = float(np.mean(tool_drops_c) - np.mean(tool_drops_i))

    return metrics


def _compute_stability_metrics(batch: DataProto, response_mask: torch.Tensor) -> dict[str, float]:
    """Collapse / instability early-warning metrics.

    Two families, both computed from data already in the batch (no rollout changes):

    Tier 1 -- GRPO signal health (`grpo/*`)
        GRPO normalizes the per-prompt group by its reward std. When every sample in a
        group gets the same reward (all-correct or all-wrong), the within-group std is 0,
        so every token in that group gets advantage 0 and contributes no gradient. The
        single strongest early-warning signal for "the model stops learning / collapses"
        is therefore the fraction of degenerate (zero-variance) groups and the resulting
        effective sample ratio -- neither of which is visible in `critic/advantages/*`.

        Grouping key is `uid` (prompt), trajectories are deduped by `traj_uid`. Because all
        turn-rows of a trajectory share that trajectory's terminal reward, a group's
        zero-variance status is identical at turn-level and trajectory-level; we report the
        more interpretable trajectory-level view (std "across the N samples of a prompt").

    Tier 2 -- generation diversity / repetition (`gen/*`)
        Entropy collapse usually shows up first as repetitive / mode-collapsed text and as
        identical generations for the same prompt, before `actor/entropy`'s mean moves much.
        We measure token-level trigram repetition, distinct-2, the unique-response ratio
        within each prompt group, and pass@1 vs pass@group (diversity headroom).
    """
    metrics: dict[str, float] = {}

    if "uid" not in batch.non_tensor_batch:
        return metrics

    prompt_uids = batch.non_tensor_batch["uid"]
    bsz = len(prompt_uids)

    # Dedup rows -> trajectories. Multi-turn replicates one trajectory across several rows.
    traj_uids = batch.non_tensor_batch.get("traj_uid")
    if traj_uids is not None:
        unique_traj, first_idx = np.unique(traj_uids, return_index=True)
    else:
        unique_traj, first_idx = None, np.arange(bsz)

    # Per-trajectory scalar reward: prefer terminal episode reward, else token-level score sum.
    ep_r = batch.non_tensor_batch.get("episode_rewards")
    if ep_r is not None:
        traj_reward = np.asarray(ep_r[first_idx], dtype=np.float32)
    elif "token_level_scores" in batch.batch:
        scores = batch.batch["token_level_scores"].sum(-1).detach().cpu().numpy()
        traj_reward = scores[first_idx].astype(np.float32)
    else:
        return metrics

    traj_group = np.asarray(prompt_uids)[first_idx]
    traj_correct = (traj_reward > 0).astype(np.float32)

    # ===== Tier 1: GRPO group signal health =====
    group2idx: dict[Any, list[int]] = defaultdict(list)
    for j, g in enumerate(traj_group):
        group2idx[g].append(j)

    n_groups = len(group2idx)
    stds: list[float] = []
    zero_var_groups = 0
    all_correct_groups = 0
    all_wrong_groups = 0
    effective_traj = 0
    total_traj = 0
    pass_at_group_hits = 0
    for idxs in group2idx.values():
        r = traj_reward[idxs]
        c = traj_correct[idxs]
        n = len(r)
        total_traj += n
        stds.append(float(r.std(ddof=1)) if n > 1 else 0.0)
        # max == min => zero within-group variance => advantage 0 for the whole group.
        if r.max() == r.min():
            zero_var_groups += 1
        else:
            effective_traj += n
        if c.min() == 1.0:
            all_correct_groups += 1
        if c.max() == 0.0:
            all_wrong_groups += 1
        if c.max() == 1.0:
            pass_at_group_hits += 1

    if n_groups > 0:
        metrics["grpo/group_reward_std_mean"] = float(np.mean(stds))
        metrics["grpo/zero_var_group_ratio"] = zero_var_groups / n_groups
        metrics["grpo/all_correct_ratio"] = all_correct_groups / n_groups
        metrics["grpo/all_wrong_ratio"] = all_wrong_groups / n_groups
        metrics["grpo/n_groups"] = float(n_groups)
        metrics["grpo/group_size_mean"] = total_traj / n_groups
    if total_traj > 0:
        metrics["grpo/effective_sample_ratio"] = effective_traj / total_traj
        metrics["gen/pass_at_1"] = float(traj_correct.mean())
    if n_groups > 0:
        metrics["gen/pass_at_group"] = pass_at_group_hits / n_groups
        if "gen/pass_at_1" in metrics:
            metrics["gen/pass_gap"] = metrics["gen/pass_at_group"] - metrics["gen/pass_at_1"]

    # ===== Tier 2: generation diversity / repetition =====
    if "responses" not in batch.batch:
        return metrics

    responses = batch.batch["responses"].detach().cpu().numpy()
    rmask = response_mask.detach().cpu().numpy().astype(bool)

    rep3: list[float] = []
    distinct2: list[float] = []
    for i in range(bsz):
        toks = responses[i][rmask[i]].tolist()
        L = len(toks)
        if L >= 3:
            tri = [(toks[t], toks[t + 1], toks[t + 2]) for t in range(L - 2)]
            rep3.append(1.0 - len(set(tri)) / len(tri))
        if L >= 2:
            bi = [(toks[t], toks[t + 1]) for t in range(L - 1)]
            distinct2.append(len(set(bi)) / len(bi))
    if rep3:
        metrics["gen/rep3_mean"] = float(np.mean(rep3))
    if distinct2:
        metrics["gen/distinct2_mean"] = float(np.mean(distinct2))

    # Unique-response ratio within each prompt group (trajectory-level signature).
    if traj_uids is not None:
        traj_to_rows: dict[Any, list[int]] = defaultdict(list)
        for row_i, u in enumerate(traj_uids):
            traj_to_rows[u].append(row_i)
        traj_sig: dict[Any, int] = {}
        for u, rows in traj_to_rows.items():
            rows_sorted = sorted(rows)
            sig = tuple(int(x) for r in rows_sorted for x in responses[r][rmask[r]].tolist())
            traj_sig[u] = hash(sig)
        group_sigs: dict[Any, list[int]] = defaultdict(list)
        for k, u in enumerate(unique_traj):
            group_sigs[traj_group[k]].append(traj_sig[u])
        ratios = [len(set(s)) / len(s) for s in group_sigs.values() if len(s) > 0]
        if ratios:
            metrics["gen/unique_response_ratio"] = float(np.mean(ratios))

    return metrics


@deprecated("verl.utils.metric.reduce_metrics")
def reduce_metrics(metrics: dict[str, list[Any]]) -> dict[str, Any]:
    """
    Reduces a dictionary of metric lists by computing the mean of each list.

    Args:
        metrics: A dictionary mapping metric names to lists of metric values.

    Returns:
        A dictionary with the same keys but with each list replaced by its mean value.

    Example:
        >>> metrics = {"loss": [1.0, 2.0, 3.0], "accuracy": [0.8, 0.9, 0.7]}
        >>> reduce_metrics(metrics)
        {"loss": 2.0, "accuracy": 0.8}
    """
    from verl.utils.metric import reduce_metrics

    return reduce_metrics(metrics)


def _compute_response_info(batch: DataProto) -> dict[str, Any]:
    """
    Computes information about prompts and responses from a batch.

    This is an internal helper function that extracts masks and lengths for prompts and responses.

    Args:
        batch: A DataProto object containing batch data with responses and attention masks.

    Returns:
        A dictionary containing:
            - response_mask: Attention mask for the response tokens
            - prompt_length: Tensor of prompt lengths for each item in the batch
            - response_length: Tensor of response lengths for each item in the batch
    """
    response_length = batch.batch["responses"].shape[-1]

    prompt_mask = batch.batch["attention_mask"][:, :-response_length]
    response_mask = batch.batch["attention_mask"][:, -response_length:]

    prompt_length = prompt_mask.sum(-1).float()
    response_length = response_mask.sum(-1).float()  # (batch_size,)

    return dict(
        response_mask=response_mask,
        prompt_length=prompt_length,
        response_length=response_length,
    )


def compute_data_metrics(batch: DataProto, use_critic: bool = True, tokenizer=None) -> dict[str, Any]:
    """
    Computes various metrics from a batch of data for PPO training.

    This function calculates metrics related to scores, rewards, advantages, returns, values,
    and sequence lengths from a batch of data. It provides statistical information (mean, max, min)
    for each metric category.

    Args:
        batch: A DataProto object containing batch data with token-level scores, rewards, advantages, etc.
        use_critic: Whether to include critic-specific metrics. Defaults to True.

    Returns:
        A dictionary of metrics including:
            - critic/score/mean, max, min: Statistics about sequence scores
            - critic/rewards/mean, max, min: Statistics about sequence rewards
            - critic/advantages/mean, max, min: Statistics about advantages
            - critic/returns/mean, max, min: Statistics about returns
            - critic/values/mean, max, min: Statistics about critic values (if use_critic=True)
            - critic/vf_explained_var: Explained variance of the value function (if use_critic=True)
            - response_length/mean, max, min, clip_ratio: Statistics about response lengths
            - prompt_length/mean, max, min, clip_ratio: Statistics about prompt lengths
            - num_turns/mean, max, min: Statistics about the number of multi-turn conversations
    """
    sequence_score = batch.batch["token_level_scores"].sum(-1)
    sequence_reward = batch.batch["token_level_rewards"].sum(-1)

    advantages = batch.batch["advantages"]
    returns = batch.batch["returns"]

    max_response_length = batch.batch["responses"].shape[-1]

    prompt_mask = batch.batch["attention_mask"][:, :-max_response_length].bool()
    response_mask = batch.batch["response_mask"].bool()

    max_prompt_length = prompt_mask.size(-1)

    response_info = _compute_response_info(batch)
    prompt_length = response_info["prompt_length"]
    response_length = response_info["response_length"]

    aborted_mask = (response_length == 0).bool()
    non_aborted_mask = ~aborted_mask

    non_aborted_sequence_score = sequence_score[non_aborted_mask]
    non_aborted_sequence_reward = sequence_reward[non_aborted_mask]

    score_mean = torch.mean(non_aborted_sequence_score).detach().item()
    score_max = torch.max(non_aborted_sequence_score).detach().item()
    score_min = torch.min(non_aborted_sequence_score).detach().item()

    reward_mean = torch.mean(non_aborted_sequence_reward).detach().item()
    reward_max = torch.max(non_aborted_sequence_reward).detach().item()
    reward_min = torch.min(non_aborted_sequence_reward).detach().item()

    valid_adv = torch.masked_select(advantages, response_mask)
    valid_returns = torch.masked_select(returns, response_mask)

    if use_critic:
        values = batch.batch["values"]
        valid_values = torch.masked_select(values, response_mask)
        return_diff_var = torch.var(valid_returns - valid_values)
        return_var = torch.var(valid_returns)

    # Aborted samples and non-aborted response length statistics
    # response_length_non_aborted/*: statistics computed on non-aborted samples only
    aborted_ratio = torch.mean(aborted_mask.float()).detach().item()

    non_aborted_response_length = response_length[non_aborted_mask]
    if non_aborted_response_length.numel() > 0:
        non_aborted_response_length_mean = torch.mean(non_aborted_response_length).detach().item()
        non_aborted_response_length_max = torch.max(non_aborted_response_length).detach().item()
        non_aborted_response_length_min = torch.min(non_aborted_response_length).detach().item()
        non_aborted_response_length_clip_ratio = (
            torch.mean(torch.eq(non_aborted_response_length, max_response_length).float()).detach().item()
        )
    else:
        raise ValueError("All samples are aborted, this should not happen.")

    metrics = {
        # score
        "critic/score/mean": score_mean,
        "critic/score/max": score_max,
        "critic/score/min": score_min,
        # reward
        "critic/rewards/mean": reward_mean,
        "critic/rewards/max": reward_max,
        "critic/rewards/min": reward_min,
        # adv
        "critic/advantages/mean": torch.mean(valid_adv).detach().item(),
        "critic/advantages/max": torch.max(valid_adv).detach().item(),
        "critic/advantages/min": torch.min(valid_adv).detach().item(),
        # returns
        "critic/returns/mean": torch.mean(valid_returns).detach().item(),
        "critic/returns/max": torch.max(valid_returns).detach().item(),
        "critic/returns/min": torch.min(valid_returns).detach().item(),
        **(
            {
                # values
                "critic/values/mean": torch.mean(valid_values).detach().item(),
                "critic/values/max": torch.max(valid_values).detach().item(),
                "critic/values/min": torch.min(valid_values).detach().item(),
                # vf explained var
                "critic/vf_explained_var": (1.0 - return_diff_var / (return_var + 1e-5)).detach().item(),
            }
            if use_critic
            else {}
        ),
        # response length
        "response_length/mean": torch.mean(response_length).detach().item(),
        "response_length/max": torch.max(response_length).detach().item(),
        "response_length/min": torch.min(response_length).detach().item(),
        "response_length/clip_ratio": torch.mean(torch.eq(response_length, max_response_length).float())
        .detach()
        .item(),
        # response length (non-aborted only)
        # These statistics exclude aborted samples to avoid skew from zeros
        "response_length_non_aborted/mean": non_aborted_response_length_mean,
        "response_length_non_aborted/max": non_aborted_response_length_max,
        "response_length_non_aborted/min": non_aborted_response_length_min,
        "response_length_non_aborted/clip_ratio": non_aborted_response_length_clip_ratio,
        # aborted ratio
        # Fraction of samples whose response length is zero
        "response/aborted_ratio": aborted_ratio,
        # prompt length
        "prompt_length/mean": torch.mean(prompt_length).detach().item(),
        "prompt_length/max": torch.max(prompt_length).detach().item(),
        "prompt_length/min": torch.min(prompt_length).detach().item(),
        "prompt_length/clip_ratio": torch.mean(torch.eq(prompt_length, max_prompt_length).float()).detach().item(),
    }

    # episode-level metrics (deduplicated by traj_uid for multi-turn)
    if "traj_uid" in batch.non_tensor_batch:
        unique_traj_uid, unique_idx = np.unique(batch.non_tensor_batch['traj_uid'], return_index=True)
        if "episode_rewards" in batch.non_tensor_batch:
            metrics["episode/reward/mean"] = batch.non_tensor_batch["episode_rewards"][unique_idx].mean().item()
            metrics["episode/reward/max"] = batch.non_tensor_batch["episode_rewards"][unique_idx].max().item()
            metrics["episode/reward/min"] = batch.non_tensor_batch["episode_rewards"][unique_idx].min().item()
        if "episode_lengths" in batch.non_tensor_batch:
            metrics["episode/length/mean"] = batch.non_tensor_batch["episode_lengths"][unique_idx].mean().item()
            metrics["episode/length/max"] = batch.non_tensor_batch["episode_lengths"][unique_idx].max().item()
            metrics["episode/length/min"] = batch.non_tensor_batch["episode_lengths"][unique_idx].min().item()
        if "tool_callings" in batch.non_tensor_batch:
            metrics["episode/tool_call_count/mean"] = batch.non_tensor_batch["tool_callings"][unique_idx].mean().item()
            metrics["episode/tool_call_count/max"] = batch.non_tensor_batch["tool_callings"][unique_idx].max().item()
            metrics["episode/tool_call_count/min"] = batch.non_tensor_batch["tool_callings"][unique_idx].min().item()
        for k, v in batch.non_tensor_batch.items():
            if "success_rate" in k:
                metrics[f"episode/{k}"] = v[0].item()

    # multi-turn conversation
    if "__num_turns__" in batch.non_tensor_batch:
        num_turns = batch.non_tensor_batch["__num_turns__"]
        metrics["num_turns/min"] = num_turns.min()
        metrics["num_turns/max"] = num_turns.max()
        metrics["num_turns/mean"] = num_turns.mean()

    # tool_call_counts (non-deduplicated, for backward compat)
    if "tool_callings" in batch.non_tensor_batch:
        tool_callings = batch.non_tensor_batch["tool_callings"]
        metrics["tool_call_counts/min"] = tool_callings.min()
        metrics["tool_call_counts/max"] = tool_callings.max()
        metrics["tool_call_counts/mean"] = tool_callings.mean()

    # Agentic-RL instrumentation: 2x2 cells, C_tool (Case A/B), q/m gaps, tool logprob drift.
    try:
        metrics.update(_compute_tool_metrics(batch, response_mask, tokenizer))
    except Exception as e:
        # Never let metric computation crash the training loop; surface the error.
        print(f"[metric_utils] _compute_tool_metrics failed: {type(e).__name__}: {e}")

    # Collapse / instability early-warning: GRPO signal health + generation diversity.
    try:
        metrics.update(_compute_stability_metrics(batch, response_mask))
    except Exception as e:
        print(f"[metric_utils] _compute_stability_metrics failed: {type(e).__name__}: {e}")

    return metrics


def compute_timing_metrics(batch: DataProto, timing_raw: dict[str, float]) -> dict[str, Any]:
    """
    Computes timing metrics for different processing stages in PPO training.

    This function calculates both raw timing metrics (in seconds) and per-token timing metrics
    (in milliseconds) for various processing stages like generation, reference computation,
    value computation, advantage computation, and model updates.

    Args:
        batch: A DataProto object containing batch data with responses and attention masks.
        timing_raw: A dictionary mapping stage names to their execution times in seconds.

    Returns:
        A dictionary containing:
            - timing_s/{name}: Raw timing in seconds for each stage
            - timing_per_token_ms/{name}: Per-token timing in milliseconds for each stage

    Note:
        Different stages use different token counts for normalization:
        - "gen" uses only response tokens
        - Other stages ("ref", "values", "adv", "update_critic", "update_actor") use all tokens
          (prompt + response)
    """
    response_info = _compute_response_info(batch)
    num_prompt_tokens = torch.sum(response_info["prompt_length"]).item()
    num_response_tokens = torch.sum(response_info["response_length"]).item()
    num_overall_tokens = num_prompt_tokens + num_response_tokens

    num_tokens_of_section = {
        "gen": num_response_tokens,
        **{name: num_overall_tokens for name in ["ref", "values", "adv", "update_critic", "update_actor"]},
    }

    return {
        **{f"timing_s/{name}": value for name, value in timing_raw.items()},
        **{
            f"timing_per_token_ms/{name}": timing_raw[name] * 1000 / num_tokens_of_section[name]
            for name in set(num_tokens_of_section.keys()) & set(timing_raw.keys())
        },
    }


def compute_throughout_metrics(batch: DataProto, timing_raw: dict[str, float], n_gpus: int) -> dict[str, Any]:
    """
    Computes throughput metrics for PPO training.

    This function calculates performance metrics related to token processing speed,
    including the total number of tokens processed, time per step, and throughput
    (tokens per second per GPU).

    Args:
        batch: A DataProto object containing batch data with meta information about token counts.
        timing_raw: A dictionary mapping stage names to their execution times in seconds.
                   Must contain a "step" key with the total step time.
        n_gpus: Number of GPUs used for training.

    Returns:
        A dictionary containing:
            - perf/total_num_tokens: Total number of tokens processed in the batch
            - perf/time_per_step: Time taken for the step in seconds
            - perf/throughput: Tokens processed per second per GPU

    Note:
        The throughput is calculated as total_tokens / (time * n_gpus) to normalize
        across different GPU counts.
    """
    total_num_tokens = sum(batch.meta_info["global_token_num"])
    time = timing_raw["step"]
    # estimated_flops, promised_flops = flops_function.estimate_flops(num_tokens, time)
    # f'Actual TFLOPs/s/GPU​': estimated_flops/(n_gpus),
    # f'Theoretical TFLOPs/s/GPU​': promised_flops,
    return {
        "perf/total_num_tokens": total_num_tokens,
        "perf/time_per_step": time,
        "perf/throughput": total_num_tokens / (time * n_gpus),
    }


def compute_variance_proxy_metrics(batch: DataProto, gradient_norm: float = None) -> dict[str, float]:
    """
    Compute variance proxy metrics using the simplified expected squared norm approach.

    This metric provides a computationally efficient way to monitor gradient variance
    during training. It works for any advantage estimator as long as sum_pi_squared
    is available from the actor.

    Theory:
    - Full variance: Var(g̃) = E[||g̃||²] - ||g_true||²
    - Simplified proxy (when ||g_true||² ≈ 0): Var(g̃) ≈ E[||g̃||²]
    - Using W-score approximation: E[||g̃||²] ≈ E[A² × W(τ)]

    Where W(τ) = Σ_t[1 - 2π_t(y_t) + Σπ²] is the score-norm proxy.
    """
    metrics = {}

    # Check if we have the necessary data (sum_pi_squared is required for W-score)
    if "sum_pi_squared" not in batch.batch or "old_log_probs" not in batch.batch or "advantages" not in batch.batch:
        return metrics

    # Compute W(τ) = Σ_t[1 - 2π_t(y_t) + Σπ²]
    pi_t = torch.exp(batch.batch["old_log_probs"])
    w_per_timestep = 1 - 2 * pi_t + batch.batch["sum_pi_squared"]

    # Get response mask to only consider valid tokens
    response_mask = batch.batch["response_mask"]

    # Use pre-computed rollout IS weights from batch (for variance proxy consistency with training loss)
    # IS weights are computed centrally in ray_trainer.py to avoid duplication
    rollout_is_weights = None
    if "rollout_is_weights" in batch.batch:
        # Extract pre-computed IS weights from batch (already computed in trainer)
        rollout_is_weights = batch.batch["rollout_is_weights"]

        # Scale W by (rollout IS weight)² for optimal baseline under biased estimation
        w_per_timestep = w_per_timestep * (rollout_is_weights**2).detach()

        # Note: IS weight statistics and mismatch metrics are logged in ray_trainer.py

    # Get scalar advantages (mean over timesteps)
    advantages = batch.batch["advantages"]
    # Compute mean advantage per trajectory using masked_mean
    advantages_scalar = verl_F.masked_mean(advantages, response_mask, axis=-1)

    # Compute W values (sum over timesteps)
    w_values = verl_F.masked_sum(w_per_timestep, response_mask, axis=-1)

    # ====== COMPUTE VARIANCE PROXIES ======
    # Variance proxy should match the actual gradient computation:
    # - If IS weights were computed/applied: use them in variance proxy calculation
    # - Otherwise: compute on-policy variance proxy

    # ====== PROXY 1: Signal Strength ||ḡ||² ======
    # The squared norm of the mean gradient (provided from training loop)
    proxy1_signal_strength = gradient_norm**2 if gradient_norm is not None else None

    # ====== PROXY 2: Total Power E[||ĝ_τ||²] ======
    # Measures the average of squared gradient norms (Signal + Noise)
    if rollout_is_weights is not None:
        # Off-policy with IS correction applied: use clamped weights consistently with actual gradient computation
        rollout_is_weights_scalar = verl_F.masked_mean(rollout_is_weights, response_mask, axis=-1)
        # Recover original W (before IS correction was applied in line 657)
        # Clamp to avoid division by zero when IS weights are zero
        w_original = verl_F.masked_sum(
            w_per_timestep / torch.clamp((rollout_is_weights**2).detach(), min=1e-10), response_mask, axis=-1
        )
        # Clamp W to avoid negative values (which would cause NaN in sqrt)
        w_original = torch.clamp(w_original, min=0.0)
        # Proxy 2 for off-policy: E[ρ̄² × A² × W]
        proxy2_total_power = ((rollout_is_weights_scalar**2) * (advantages_scalar**2) * w_original).mean()

    else:
        # On-policy Proxy 2: E[A² × W]
        # Clamp W to avoid negative values (which would cause NaN in sqrt)
        w_values_clamped = torch.clamp(w_values, min=0.0)
        proxy2_total_power = (advantages_scalar**2 * w_values_clamped).mean()

    # ====== PROXY 3: Pure Noise - Variance of Mean Vector ======
    # Requires ||ḡ||² from actual batch gradient
    # Formula: (1/(N-1)) × (Proxy2 - Proxy1)
    proxy3_pure_noise = None
    if proxy1_signal_strength is not None:
        batch_size = advantages_scalar.shape[0]
        if batch_size > 1:
            proxy3_pure_noise = (1.0 / (batch_size - 1)) * (proxy2_total_power - proxy1_signal_strength)
            # Ensure non-negative (can be negative due to numerical errors)
            proxy3_pure_noise = max(
                0.0, proxy3_pure_noise.item() if torch.is_tensor(proxy3_pure_noise) else proxy3_pure_noise
            )

    # Decompose into components for analysis
    expected_a_squared = (advantages_scalar**2).mean()
    expected_w = w_values.mean()

    metrics.update(
        {
            # Proxy 1: Signal Strength ||ḡ||²
            "variance_proxy/proxy1_signal_strength": (
                proxy1_signal_strength if proxy1_signal_strength is not None else 0.0
            ),
            # Proxy 2: Total Power E[||ĝ_τ||²]
            "variance_proxy/proxy2_total_power": proxy2_total_power.detach().item(),
            # Proxy 3: Pure Noise - Variance of Mean Vector
            "variance_proxy/proxy3_pure_noise": proxy3_pure_noise if proxy3_pure_noise is not None else 0.0,
            # Component metrics for debugging
            "variance_proxy/expected_a_squared": expected_a_squared.detach().item(),
            "variance_proxy/expected_w": expected_w.detach().item(),
        }
    )

    return metrics


def bootstrap_metric(
    data: list[Any],
    subset_size: int,
    reduce_fns: list[Callable[[np.ndarray], float]],
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> list[tuple[float, float]]:
    """
    Performs bootstrap resampling to estimate statistics of metrics.

    This function uses bootstrap resampling to estimate the mean and standard deviation
    of metrics computed by the provided reduction functions on random subsets of the data.

    Args:
        data: List of data points to bootstrap from.
        subset_size: Size of each bootstrap sample.
        reduce_fns: List of functions that compute a metric from a subset of data.
        n_bootstrap: Number of bootstrap iterations. Defaults to 1000.
        seed: Random seed for reproducibility. Defaults to 42.

    Returns:
        A list of tuples, where each tuple contains (mean, std) for a metric
        corresponding to each reduction function in reduce_fns.

    Example:
        >>> data = [1, 2, 3, 4, 5]
        >>> reduce_fns = [np.mean, np.max]
        >>> bootstrap_metric(data, 3, reduce_fns)
        [(3.0, 0.5), (4.5, 0.3)]  # Example values
    """
    np.random.seed(seed)
    data_np = np.array(data, dtype=object)
    n_data = len(data_np)

    # generate bootstrap indices, shape: (n_bootstrap, subset_size)
    bootstrap_idxs = np.random.choice(n_data, size=(n_bootstrap, subset_size), replace=True)

    # pre-allocate result array, shape: (n_fns, n_bootstrap)
    n_fns = len(reduce_fns)
    metric_results = np.empty((n_fns, n_bootstrap), dtype=np.float64)

    # compute metric results for each bootstrap sample
    for fn_idx, reduce_fn in enumerate(reduce_fns):
        # bootstrap sample and compute metric
        for boot_idx in range(n_bootstrap):
            sample = data_np[bootstrap_idxs[boot_idx]]
            metric_results[fn_idx, boot_idx] = reduce_fn(sample)

    # compute mean and std for each metric function
    result = [
        (float(np.mean(metric_results[fn_idx])), float(np.std(metric_results[fn_idx]))) for fn_idx in range(n_fns)
    ]
    return result


def calc_maj_val(data: list[dict[str, Any]], vote_key: str, val_key: str) -> float:
    """
    Calculate a value based on majority voting.

    This function identifies the most common value for a specified vote key
    in the data, then returns the corresponding value for that majority vote.

    Args:
        data: List of dictionaries, where each dictionary contains both vote_key and val_key.
        vote_key: The key in each dictionary used for voting/counting.
        val_key: The key in each dictionary whose value will be returned for the majority vote.

    Returns:
        The value associated with the most common vote.

    Example:
        >>> data = [
        ...     {"pred": "A", "val": 0.9},
        ...     {"pred": "B", "val": 0.8},
        ...     {"pred": "A", "val": 0.7}
        ... ]
        >>> calc_maj_val(data, vote_key="pred", val_key="val")
        0.9  # Returns the first "val" for the majority vote "A"
    """
    vote2vals = defaultdict(list)
    for d in data:
        vote2vals[d[vote_key]].append(d[val_key])

    vote2cnt = {k: len(v) for k, v in vote2vals.items()}
    maj_vote = max(vote2cnt, key=vote2cnt.get)

    maj_val = vote2vals[maj_vote][0]

    return maj_val


def process_validation_metrics(
    data_sources: list[str], sample_uids: list[str], infos_dict: dict[str, list[Any]], seed: int = 42
) -> dict[str, dict[str, dict[str, float]]]:
    """
    Process validation metrics into a structured format with statistical analysis.

    This function organizes validation metrics by data source and prompt, then computes
    various statistical measures including means, standard deviations, best/worst values,
    and majority voting results. It also performs bootstrap sampling to estimate statistics
    for different sample sizes.

    Args:
        data_sources: List of data source identifiers for each sample.
        sample_uids: List of sample uids corresponding to each sample.
        infos_dict: Dictionary mapping variable names to lists of values for each sample.
        seed: Random seed for bootstrap sampling. Defaults to 42.

    Returns:
        A nested dictionary with the structure:
        {
            data_source: {
                variable_name: {
                    metric_name: value
                }
            }
        }

        Where metric_name includes:
        - "mean@N": Mean value across N samples
        - "std@N": Standard deviation across N samples
        - "best@N/mean": Mean of the best values in bootstrap samples of size N
        - "best@N/std": Standard deviation of the best values in bootstrap samples
        - "worst@N/mean": Mean of the worst values in bootstrap samples
        - "worst@N/std": Standard deviation of the worst values in bootstrap samples
        - "maj@N/mean": Mean of majority voting results in bootstrap samples (if "pred" exists)
        - "maj@N/std": Standard deviation of majority voting results (if "pred" exists)

    Example:
        >>> data_sources = ["source1", "source1", "source2"]
        >>> sample_uids = ["uid1", "uid1", "uid2"]
        >>> infos_dict = {"score": [0.8, 0.9, 0.7], "pred": ["A", "A", "B"]}
        >>> result = process_validation_metrics(data_sources, sample_uids, infos_dict)
        >>> # result will contain statistics for each data source and variable
    """
    # Group metrics by data source, prompt and variable
    data_src2uid2var2vals = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for sample_idx, data_source in enumerate(data_sources):
        uid = sample_uids[sample_idx]
        var2vals = data_src2uid2var2vals[data_source][uid]
        for var_name, var_vals in infos_dict.items():
            var2vals[var_name].append(var_vals[sample_idx])

    np_mean = np.mean
    np_std = np.std
    reduce_fns_best_worst = [np.max, np.min]
    n_bootstrap = 1000

    # 2. cache ns list
    def gen_ns(n_resps: int) -> list[int]:
        if n_resps <= 1:
            return []
        ns = []
        n = 2
        while n < n_resps:
            ns.append(n)
            n *= 2
        ns.append(n_resps)
        return ns

    ns_cache = {}

    # 3. cache metric results
    data_src2uid2var2metric = {}

    # 4. flatten loop
    for data_source, uid2var2vals in data_src2uid2var2vals.items():
        # create uid dict
        uid_dict = data_src2uid2var2metric.setdefault(data_source, {})

        for uid, var2vals in uid2var2vals.items():
            pred_vals = var2vals.get("pred")
            has_pred = pred_vals is not None
            var_dict = uid_dict.setdefault(uid, {})

            for var_name, var_vals in var2vals.items():
                # skip empty or string values
                if not var_vals or isinstance(var_vals[0], str):
                    continue

                # compute mean and std
                n_resps = len(var_vals)
                metric = {f"mean@{n_resps}": float(np_mean(var_vals))}

                if n_resps > 1:
                    metric[f"std@{n_resps}"] = float(np_std(var_vals))

                    # cache ns list
                    if n_resps not in ns_cache:
                        ns_cache[n_resps] = gen_ns(n_resps)
                    ns = ns_cache[n_resps]

                    # compute best/worst metrics
                    for n in ns:
                        # compute best/worst metrics
                        (bon_mean, bon_std), (won_mean, won_std) = bootstrap_metric(
                            data=var_vals,
                            subset_size=n,
                            reduce_fns=reduce_fns_best_worst,
                            n_bootstrap=n_bootstrap,
                            seed=seed,
                        )
                        metric[f"best@{n}/mean"] = bon_mean
                        metric[f"best@{n}/std"] = bon_std
                        metric[f"worst@{n}/mean"] = won_mean
                        metric[f"worst@{n}/std"] = won_std

                        # compute maj metrics
                        if has_pred:
                            # create vote_data
                            vote_data = [
                                {"val": val, "pred": pred} for val, pred in zip(var_vals, pred_vals, strict=True)
                            ]
                            # compute maj metrics
                            [(maj_n_mean, maj_n_std)] = bootstrap_metric(
                                data=vote_data,
                                subset_size=n,
                                reduce_fns=[partial(calc_maj_val, vote_key="pred", val_key="val")],
                                n_bootstrap=n_bootstrap,
                                seed=seed,
                            )
                            metric[f"maj@{n}/mean"] = maj_n_mean
                            metric[f"maj@{n}/std"] = maj_n_std

                var_dict[var_name] = metric

    # Aggregate metrics across uids
    data_src2var2metric2uid_vals = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for data_source, uid2var2metric in data_src2uid2var2metric.items():
        for uid, var2metric in uid2var2metric.items():
            for var_name, metric in var2metric.items():
                for metric_name, metric_val in metric.items():
                    data_src2var2metric2uid_vals[data_source][var_name][metric_name].append(metric_val)

    data_src2var2metric2val = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))
    for data_source, var2metric2uid_vals in data_src2var2metric2uid_vals.items():
        for var_name, metric2uid_vals in var2metric2uid_vals.items():
            for metric_name, uid_vals in metric2uid_vals.items():
                data_src2var2metric2val[data_source][var_name][metric_name] = np.mean(uid_vals)
    return data_src2var2metric2val
