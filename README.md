<h1 align="center">Rubric Rewards from Item Response Theory</h1>

<p align="center">
  Milad Yazdani, Yaser Souri, Xiren Zhou, Pranit Chawla,<br>
  Dena Shahriari, Subhojit Som, Xia Song
</p>

<p align="center">
  <a href="https://openreview.net/forum?id=cMlT1B1jE2"><img src="assets/badges/paper.svg" alt="ICLR 2027 paper on OpenReview" height="34"></a>
  <a href="https://milad1378yz.github.io/rrt/"><img src="assets/badges/project.svg" alt="RRT project page with interactive demo" height="34"></a>
  <a href="https://www.youtube.com/watch?v=EjtWicbvJr0"><img src="assets/badges/video.svg" alt="Watch the RRT video on YouTube" height="34"></a>
  <a href="https://www.microsoft.com/en-us/research/publication/rubric-rewards-from-item-response-theory/"><img src="assets/badges/microsoft.svg" alt="Microsoft Research publication" height="34"></a>
  <a href="#citation"><img src="assets/badges/bibtex.svg" alt="Cite RRT with BibTeX" height="34"></a>
</p>

**Rubric Response Theory (RRT)** turns pass/fail rubric verdicts into rewards for LLM reinforcement learning. Two responses can earn the same points while passing different criteria. RRT estimates response quality from that pattern and uses Fisher information to choose which criteria to judge next.

[Installation](#installation) | [Experiments](#experiments) | [GRPO with veRL](#minimal-grpo-with-verl) | [Adaptive selection](#adaptive-criterion-selection) | [Evaluation](#evaluation)

## Results

With **half the criterion budget**, adaptive RRT scored within 0.1 percentage points of fully judged vanilla GRPO. On Medical and Science it used **49% fewer judge requests** than RRT with the same frozen network and full judging.

| GRPO reward | Criteria judged | Macro criterion score |
| :--- | ---: | ---: |
| Vanilla rubric points | 100% | 73.4 |
| RRT with adaptive Fisher selection, frozen RPN | 50% | 73.4 |
| RRT with full judging, frozen RPN | 100% | 74.6 |
| RRT with full judging, online RPN | 100% | **75.1** |

The scores average criterion satisfaction across Medical, Science, Rubrics as Rewards Science, and RubricBench with Qwen3.5-4B. Full judging with online updates gained **1.7 points** over vanilla GRPO. See [Tables 2, 4 and 29](https://openreview.net/pdf?id=cMlT1B1jE2).

## RRT in action

[Try the interactive demo on Hugging Face](https://huggingface.co/spaces/Miladyz/rrt) or [watch the video tutorial](https://www.youtube.com/watch?v=EjtWicbvJr0).

The Response Parameter Network (RPN) predicts each criterion's difficulty and discrimination from the prompt and criterion text. RRT infers the most likely quality given the verdicts and a Gaussian prior. Online EM updates the RPN as the policy changes.

Use [`RRTReward`](reward.py) in a [GRPO or PPO training loop](#policy-training). For fewer LLM judge calls, use [adaptive criterion selection](#adaptive-criterion-selection) with a frozen RPN.

<details>
<summary>How equal point totals lead to different rewards</summary>

![RRT assigns different quality rewards to responses with equal rubric point totals, using the difficulty and discrimination of the criteria they pass.](assets/GMatrixReward.gif)

</details>

<details>
<summary>From verdicts to a reward: quality inference</summary>

The E step combines the criterion verdicts with a Gaussian quality prior and finds the maximum a posteriori (MAP) quality by bisection. This inferred quality is the reward.

![Criterion verdicts reshape the quality posterior, then bisection finds its mode to obtain the RRT reward.](assets/EStepSearch.gif)

</details>

## Installation

Use Python 3.10+ and PyTorch 2.1+.

```bash
git clone https://github.com/milad1378yz/rrt.git
cd rrt
conda create --name rrt python=3.10 -y
conda activate rrt
python -m pip install -e ".[pipeline]"
export OPENAI_API_KEY="your-api-key"
```

Set `JUDGE_MODEL` if you want to override the default judge model. A CUDA GPU is recommended for rollout generation and RPN fitting.

## Experiments

The commands below use RubricHub Science as the example.

[Prepare data](#dataset-preparation) | [Judge rollouts](#rollout-generation-and-judging) | [Fit the RPN](#rpn-fitting) | [Train the policy](#policy-training) | [Evaluate](#evaluation)

### Dataset preparation

Choose one converter:

```bash
# RubricHub Medical
python -m data_prep.convert_rubrichub --domain Medical

# RubricHub Science
python -m data_prep.convert_rubrichub --domain Science

# Rubrics as Rewards Science
python -m data_prep.convert_rar_science

# RubricBench
python -m data_prep.convert_rubricbench
```

Use `--out-dir /path/to/output` to change a converter's output directory.

### Rollout generation and judging

```bash
python build_rollout_cache.py \
  --data-dir data/datasets/rubrichub_science_irt \
  --output data/caches/science_base \
  --model /path/to/base-policy-checkpoint
```

This command uses the policy checkpoint's native chat template and calls the configured judge for each rubric criterion. Use `python build_rollout_cache.py --help` to change generation, judging, split, or device options.

### RPN fitting

The RPN predicts criterion difficulty and discrimination from the prompt and criterion text. In each M step, it fits the observed verdicts while holding the inferred quality targets fixed.

![The M step adjusts a criterion's difficulty and discrimination to fit observed pass and fail verdicts at fixed quality targets.](assets/MStepFit.gif)

```bash
python fit_rpn.py \
  --cache data/caches/science_base \
  --output data/rpn/science
```

The fitted checkpoint is written to `data/rpn/science/rpn.pt`. Use `python fit_rpn.py --help` to select another embedding model or training configuration.

### Policy training

Collect all rollout records for a policy step, train the policy with their rewards, and then update and save the RPN:

```python
from reward import RRTReward

rrt = RRTReward("data/rpn/science/rpn.pt", online=True)

records = [
    rrt.score_from_verdicts(
        prompt,
        rubrics,
        presence,
    )
    for prompt, rubrics, presence in policy_step_rollouts
]

run_policy_update([record.reward for record in records])
rrt.update(records)
rrt.save("checkpoints/step_001/rpn.pt")
```

Each `rubrics` value is a list of dictionaries with `criterion` and `points` fields. Each `presence` value is the aligned Boolean verdict vector. Replace `policy_step_rollouts` and `run_policy_update` with the corresponding values and call from your trainer.

To let this package judge a response, pass a `RubricJudge` to `RRTReward` and call `score_response`.

#### Minimal GRPO with veRL

Install [veRL](https://verl.readthedocs.io/en/latest/start/install.html) with the rollout backend required by your hardware. The dataset converters above already write the `prompt`, `reward_model`, and `extra_info` fields expected by veRL.

```bash
git clone https://github.com/verl-project/verl.git /path/to/verl
python -m pip install -e "/path/to/verl[vllm]"
```

For the smallest integration, use a frozen RPN through veRL's custom reward function. Save this adapter as `verl_rrt_reward.py` in the repository root:

```python
from functools import lru_cache

from core.judge import RubricJudge
from reward import RRTReward


@lru_cache(maxsize=None)
def load_rrt(checkpoint, device):
    return RRTReward(
        checkpoint,
        device=device,
        online=False,
        judge=RubricJudge(),
    )


def compute_score(
    data_source,
    solution_str,
    ground_truth,
    extra_info=None,
    checkpoint="",
    device="cpu",
):
    info = extra_info or {}
    return load_rrt(checkpoint, device).score_response(
        info["user_prompt"],
        solution_str,
        info["rubrics_full"],
    ).reward
```

Start from [veRL's FSDP GRPO launcher](https://github.com/verl-project/verl/blob/main/examples/grpo_trainer/run_qwen3_8b_fsdp.sh) and add the RRT reward overrides:

```bash
RRT_ROOT=/absolute/path/to/rrt
VERL_ROOT=/absolute/path/to/verl

cd "$VERL_ROOT"
PYTHONPATH="$RRT_ROOT:${PYTHONPATH:-}" \
MODEL_PATH=/path/to/base-policy-checkpoint \
bash examples/grpo_trainer/run_qwen3_8b_fsdp.sh \
  data.train_files="$RRT_ROOT/data/datasets/rubrichub_science_irt/train.parquet" \
  data.val_files="$RRT_ROOT/data/datasets/rubrichub_science_irt/val.parquet" \
  reward.custom_reward_function.path="$RRT_ROOT/verl_rrt_reward.py" \
  reward.custom_reward_function.name=compute_score \
  reward.num_workers=1 \
  "+reward.custom_reward_function.reward_kwargs.checkpoint=$RRT_ROOT/data/rpn/science/rpn.pt" \
  "+reward.custom_reward_function.reward_kwargs.device=cpu" \
  "+ray_kwargs.ray_init.runtime_env.env_vars.PYTHONPATH=$RRT_ROOT" \
  'trainer.logger=["console"]'
```

This minimal veRL hook returns the RRT MAP quality from a frozen RPN. The pointwise reward hook has no policy-step callback, so online RPN updates require a custom veRL reward manager. Use the framework-independent loop above when implementing `rrt.update(records)` once per policy step.

#### Adaptive criterion selection

With a frozen RPN, adaptive selection judges the criterion with the largest total Fisher information across the response group, updates the quality estimates, and repeats until the criterion budget is reached. The animation illustrates selection on a rubric with five criteria.

![Adaptive Fisher selection chooses informative criteria and updates response quality estimates after each judging step.](assets/FisherInfo.gif)

```python
from core.judge import RubricJudge
from reward import RRTReward

rrt = RRTReward(
    "data/rpn/science/rpn.pt",
    online=False,
    judge=RubricJudge(),
)

records, selected = rrt.score_group_adaptive(
    prompt,
    responses,
    rubrics,
    budget=criterion_budget,
)
```

### Evaluation

First build a test cache for each policy:

```bash
python build_rollout_cache.py \
  --data-dir data/datasets/rubrichub_science_irt \
  --output data/caches/science_base_test \
  --model /path/to/base-policy-checkpoint \
  --splits test

python build_rollout_cache.py \
  --data-dir data/datasets/rubrichub_science_irt \
  --output data/caches/science_rrt_test \
  --model /path/to/rrt-policy-checkpoint \
  --splits test
```

Then compare the judged caches:

```bash
python evaluate.py \
  --data data/datasets/rubrichub_science_irt/test.parquet \
  --reference base \
  --output results/science.json \
  base=data/caches/science_base_test \
  rrt=data/caches/science_rrt_test
```

Use `python evaluate.py --help` for evaluation options.

## Citation

[BibTeX file](docs/rrt.bib) | [Citation metadata](CITATION.cff) | [2026 preprint](https://doi.org/10.48550/arXiv.2609.35646)

```bibtex
@inproceedings{yazdani2027rubric,
  title     = {Rubric Rewards from Item Response Theory},
  author    = {Yazdani, Milad and Souri, Yaser and Zhou, Xiren and
               Chawla, Pranit and Shahriari, Dena and Som, Subhojit and
               Song, Xia},
  booktitle = {International Conference on Learning Representations},
  year      = {2027},
  url       = {https://openreview.net/forum?id=cMlT1B1jE2}
}
```
