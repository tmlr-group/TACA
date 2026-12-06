<h1 align="center">
<b>When Credit Turns Against Tools: Transition-Aware Credit Assignment in Agentic Reinforcement Learning</b>
</h1>

Agentic reinforcement learning with verifiable rewards trains language models through multi-turn tool interactions, yet their reasoning performance and tool-calling ability can decline during training. We trace this degradation to three coupled mechanisms: (1) *tool-token imbalance* produces negative overall tool credit when incorrect trajectories contain more tool tokens per turn than correct ones; (2) *aggregation amplification* can further strengthen this negative signal as token-mean aggregation gives longer incorrect trajectories greater weight in policy updates; and (3) *failure-driven retries* prolong trajectories as models tend to call tools again after execution errors, extending potential negative credit to recovery attempts. To counter this suppression, we propose **Transition-Aware Credit Assignment (TACA)**, which targets the transition from reasoning to tool use through supervision of both call initiation and generation. Across models and tasks, TACA improves performance and sustains more reliable tool interaction during training, raising mean accuracy over MT-GRPO on six reasoning benchmarks by 4.61 percentage points for Qwen2.5-1.5B and 3.61 for Qwen2.5-3B.

The paper can be found in [arXiv](https://arxiv.org/abs/2611.11330).

## ✨ Key features

<p align="center">
  <img src="assets/taca.png" width="95%" alt="TACA overview: Advantage Projection, Decision Contrast, and Supervised Replay">
</p>

TACA augments multi-turn GRPO with token-level advantage adjustments and auxiliary replay supervision targeting the transition from reasoning to external tool calls. The framework consists of three components, each described below with its configuration knobs and code path; see the paper for full derivations and ablations.

### Advantage Projection
For each prompt $x$, let $\mathcal{Z}$ denote the model-generated tokens forming executed tool calls across its sampled trajectories, and let $A_i$ denote the turn-level GRPO advantage of trajectory $i$. Advantage Projection neutralizes negative aggregate tool credit by adding a minimal uniform offset to all tokens in $\mathcal{Z}$:

$$\bar{A}_{x,\mathcal{Z}} = \frac{1}{|\mathcal{Z}|} \sum_{(i,h,t)\in\mathcal{Z}} A_i, \qquad b_{x,\mathcal{Z}} = \max\{-\bar{A}_{x,\mathcal{Z}}, 0\}.$$

This projects the tool-token advantage vector onto the halfspace of nonnegative mean while preserving reward-dependent advantage differences $A_i - A_j$ within the prompt group.

- Knob: `algorithm.taca.enable_realized_debias` (default `true`).
- Code: [`compute_taca_outcome_advantage`](verl/trainer/ppo/core_algos.py) and [`build_action_tag_masks`](verl/trainer/ppo/action_tag_masks.py).

### Decision Contrast
To guide the choice between tool use and direct answering, Decision Contrast compares the mean terminal rewards of tool-using trajectories $\mathcal{T}_x$ and direct-answer trajectories $\mathcal{N}_x$ sampled for the same prompt (counting each trajectory once):

$$U_x = \frac{n_x}{n_x + \eta}\left(\bar{R}_{\mathcal{T}_x} - \bar{R}_{\mathcal{N}_x}\right), \qquad n_x = \min\{|\mathcal{T}_x|, |\mathcal{N}_x|\}.$$

It applies $+\lambda_{\mathrm{dc}} U_x$ to tool-call opening tokens $\mathcal{Z}_{\mathrm{dec}}$ (e.g., `<python_code>`) and $-\lambda_{\mathrm{dc}} U_x$ to answer-opening tokens $\mathcal{Z}_{\mathrm{dir}}$ (e.g., `<answer>`).

- Knobs: `algorithm.taca.enable_gic` (default `true`), `algorithm.taca.lambda_gic` (i.e. $\lambda_{\mathrm{dc}}$, default `0.25`), `algorithm.taca.gic_shrinkage` (i.e. $\eta$, default `2.0`), and `algorithm.taca.enable_direct_action_contrast` (default `true`).
- Code: [`compute_taca_outcome_advantage`](verl/trainer/ppo/core_algos.py).

### Supervised Replay
Supervised Replay maintains a fixed-capacity FIFO buffer of context-response pairs $(c, y)$ from tool-calling turns in trajectories that achieve correct final answers. At each policy update, TACA uniformly samples a replay minibatch $\mathcal{D}_{\mathrm{rep}}$ and minimizes the masked negative log-likelihood on tool-call tokens jointly with the PPO objective:

$$\mathcal{L}_{\mathrm{rep}}(\theta) = -\frac{1}{M_{\mathrm{rep}}} \sum_{(c,y)\in\mathcal{D}_{\mathrm{rep}}} \sum_{t=1}^{|y|} m_t^{\mathrm{rep}}(c,y)\log \pi_\theta(y_t \mid c, y_{<t}).$$

- Knobs: `algorithm.taca.enable_anchor_replay` (default `true`), `algorithm.taca.anchor_coef` (i.e. $\lambda_{\mathrm{rep}}$, default `0.05`), `algorithm.taca.anchor_buffer_size` (default `512`), and `algorithm.taca.anchor_replay_batch_size` (default `32`).
- Code: [`verl/trainer/ppo/ray_trainer.py`](verl/trainer/ppo/ray_trainer.py) (FIFO buffer management and rank-aligned replay scheduling) and [`verl/workers/actor/dp_actor.py`](verl/workers/actor/dp_actor.py) (joint policy and replay gradient update).

## 🛠️ Installation

Use Linux (`x86_64`), Python 3.12, and a CUDA 12.8 toolkit with `nvcc` (required for FlashAttention):

```bash
conda create -n taca python==3.12 -y
conda activate taca

git clone https://github.com/tmlr-group/TACA.git
cd TACA

bash installation.sh
```

The installer installs the CUDA 12.8 build of PyTorch 2.10, vLLM 0.18.0, Transformers 4.57.6, and FlashAttention 2.8.3. The Python tool executes generated code in a local subprocess under the training account.

Verify the installation with the CPU regression suite:

```bash
python -m unittest discover -s tests -v
```

## 🚀 Quick start

### 1. Prepare datasets

Convert the [MATH training and test splits](https://huggingface.co/datasets/DigitalLearningGmbH/MATH-lighteval) to parquet:

```bash
python -m examples.data_preprocess.prepare_rl_training_data \
  --data_source DigitalLearningGmbH/MATH-lighteval \
  --splits train,test \
  --local_dir ./data
```

Outputs are written under `data/DigitalLearningGmbH/MATH-lighteval/`.

To replicate the paper's 32-sample evaluation protocol with `actor_rollout_ref.rollout.val_kwargs.n=1`, build a merged validation parquet repeating each benchmark 32× via [`prepare_rl_validation_data.py`](examples/data_preprocess/prepare_rl_validation_data.py):

```bash
python -m examples.data_preprocess.prepare_rl_validation_data \
  --data_sources HuggingFaceH4/MATH-500 math-ai/amc23 \
  --splits test \
  --repeat 32 32 \
  --local_dir ./data
```

This writes `data/merged_validation_data/test.parquet`, which can be passed to the trainer via `VAL_FILE=./data/merged_validation_data/test.parquet`. Adjust `--data_sources`, `--splits`, and `--repeat` to match your target benchmarks (e.g., MATH500, AIME24, AIME25, AMC23, OlympiadBench, GSM8K).

### 2. Train with TACA

Run the reference multi-turn math training recipe (`Qwen/Qwen2.5-1.5B-Instruct` on MATH, targeting 2× A800 GPUs by default):

```bash
bash examples/training/train_taca_math_1.5b.sh
```

Override `MODEL_PATH`, `TRAIN_FILE`, `VAL_FILE`, `OUTPUT_DIR`, `N_GPUS`, or `LAMBDA_GIC` via environment variables, select GPUs with `CUDA_VISIBLE_DEVICES`, and pass any additional Hydra overrides on the command line:

```bash
CUDA_VISIBLE_DEVICES=0,1 \
VAL_FILE=./data/merged_validation_data/test.parquet \
bash examples/training/train_taca_math_1.5b.sh
```

### 3. Run the matched MT-GRPO baseline *(optional)*

To inspect the resolved Hydra configuration or run the matched turn-level MT-GRPO baseline under the exact same environment and rollout budget:

```bash
bash examples/training/train_taca_math_1.5b.sh --cfg job --resolve
OUTPUT_DIR=./checkpoints/grpo-math-1.5b bash examples/training/train_taca_math_1.5b.sh algorithm.adv_estimator=grpo
```

## 📁 Code structure

```text
TACA/
├── assets/
│   └── taca.png                        # Method overview figure
├── examples/
│   ├── training/
│   │   └── train_taca_math_1.5b.sh     # Reference TACA math training launcher
│   └── data_preprocess/                # Training & validation parquet builders
├── agent_system/
│   ├── environments/
│   │   ├── informal_math_training/     # Multi-turn math env, action parser & verifiers
│   │   └── prompts/                    # Agent interaction prompt templates
│   ├── multi_turn_rollout/             # Multi-turn rollout collection & masking
│   ├── memory/                         # Interaction history management
│   └── reward_manager/                 # Terminal episode reward manager
├── tools/
│   ├── core.py                         # Tool group interface
│   ├── manager.py                      # Informal math tool manager
│   └── python_code.py                  # Subprocess Python execution tool
├── verl/
│   ├── trainer/
│   │   ├── config/                     # Hydra configs & TACAConfig dataclass
│   │   └── ppo/
│   │       ├── action_tag_masks.py     # Executed tool/decision span token alignment
│   │       ├── core_algos.py           # Advantage Projection & Decision Contrast
│   │       └── ray_trainer.py          # Replay buffer & controller training loop
│   └── workers/actor/dp_actor.py       # Joint PPO + Supervised Replay actor update
└── tests/                              # Unit tests for spans, credit, buffer & DDP updates
```

## 🙏 Acknowledgement

TACA is built on top of [AlphaApollo](https://github.com/tmlr-group/AlphaApollo), [verl](https://github.com/volcengine/verl), and [verl-agent](https://github.com/langfengQ/verl-agent). We sincerely thank the contributors of these projects for their valuable work and support. See [LICENSE](LICENSE) and [Notice.txt](Notice.txt) for license details.

## 📚 Cite

If you find **TACA** useful in your research, please consider citing our work:

```bibtex
@inproceedings{lu2026taca,
    title={When Credit Turns Against Tools: Transition-Aware Credit Assignment in Agentic Reinforcement Learning},
    author={Xiangyu Lu and Zhanke Zhou and Jiazhe Ning and Chentao Cao and Jiangchao Yao and Bo Han},
    booktitle={Advances in Neural Information Processing Systems (NeurIPS)},
    year={2026},
}
```
