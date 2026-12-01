# Learning RL by building it: GRPO on logged conversations

A reinforcement-learning experiment in notebooks. It takes `Anthropic/hh-rlhf`, rewards each reply by what the human said next, and trains a small language model with **GRPO-TCR**.

> **Content warning.** The dataset has a harmlessness portion with offensive and harmful text. Some of it appears in notebook outputs.

## Results

**GRPO learned to treat good and bad replies differently.** On validation, the gap between replies rewarded +1 and −1 grew over training.

![Separation between +1 and -1 replies rising from 0 to about 0.37 over 1,600 training steps](assets/separation.png)

| Run | Reward from | Steps | Separation on test (± standard error) |
|---|---|---|---|
| `grpo_tcr_training.ipynb` | `Qwen3-8B` judge | 240 | +0.163 ± 0.029 |
| Scaled up (`kaggle/`) | Keyword lexicon, 53,370 rows | 1,600 | **+0.409 ± 0.074** |

*Separation* is the change in log-probability per token of +1 replies minus that of −1 replies, against the untrained model. Above zero is the intended direction. Each run is measured against its own reward labels, so the two rows are not directly comparable.

In the scaled-up run, the validation shifts at the selected checkpoint came out in the same order as the rewards: **−1 replies −0.37, 0 replies −0.18, +1 replies +0.02**. So the gap comes mainly from bad replies becoming less likely.

**What did not improve:** the model got no clearly better at picking the reply people preferred (54.3% untrained, 54.7% trained, 1,000 held-out pairs; 50% is chance). The training signal works, but a better model has not been shown yet.

## The experiment

```mermaid
flowchart LR
    A[hh-rlhf dialogues] --> B[reply + next human message]
    B --> C[reward: +1 / 0 / -1]
    C --> D[GRPO-TCR training<br/>Qwen3-0.6B + LoRA]
    D --> E[held-out evaluation]
```

The reward is **hindsight**: thanks from the human suggests the reply worked; "that's not what I asked" suggests it failed.

| Term | Meaning |
|---|---|
| **Policy** | The model being trained |
| **Reference** | The same model, frozen as it was before training |
| **GRPO** | RL with no value network: a reply's advantage is its reward compared with the rest of its group |
| **TCR** | **T**oken-level loss, **C**lip-higher, overlong **R**eward shaping |
| **LoRA** | Training small add-on matrices instead of all the weights. Switched off, you get the reference back |

Advantage over a group of rewards, and the objective (maximised) averaged over the real tokens of a batch:

$$A_i = \frac{r_i - \mathrm{mean}(r)}{\mathrm{std}(r)}$$

$$J = \mathrm{mean}_t \left[ \min\left( \rho_t A,\ \mathrm{clip}(\rho_t, 0.8, 1.28)\, A \right) \right] - 0.01 \cdot \mathrm{mean}_t \left[ \log \rho_t \right]$$

Here $\rho_t$ is the probability of token $t$ under the policy divided by its probability under the reference.

Two differences from textbook GRPO: it trains on **replies already in the dataset** (not ones the policy writes), and the group is a **balanced batch of 8** (not several replies to one prompt).

## Notebooks, in order

| # | Notebook | What it does | Needs |
|---|---|---|---|
| 1 | `grpo_pipeline.ipynb` | Download, parse into (state, action, next state), build splits | CPU |
| 2 | `mini_dataset.ipynb` | Draw a small 80/10/10 set without leakage | CPU |
| 3 | `policy_rollouts.ipynb` | Load the policy, get per-token log-probabilities | CPU |
| 4 | `judge_scoring.ipynb` | Score replies with `Qwen/Qwen3-8B` (5 votes each) | GPU |
| 5 | `prm_rewards.ipynb` | Majority vote, length penalty, advantages | CPU |
| 6 | `grpo_tcr_training.ipynb` | Loss with property tests, training loop, evaluation | CPU or GPU |
| 7 | `policy_compare.ipynb` | What does the trained model write, compared with the reference? | CPU or GPU |

## Running it

```bash
pip install torch transformers accelerate peft datasets pandas numpy psutil matplotlib huggingface_hub
```

Settings are read from environment variables; to change one, put `%env NAME=value` in a cell above the notebook's settings.

- **No GPU?** Skip step 4 and use the lexicon reward: in step 5 set `REWARD_DIR=data/mini_rewards` and `JUDGE_VOTES_DIR=none`, then in step 6 set `REWARD_DIR=data/mini_rewards`.
- **Step 7** points at one of my training runs by default. Set `ADAPTER` to your own `data/grpo_runs/<timestamp>/adapter_best`.
- **Hardware used:** a 16 GB laptop (CPU) for small training runs and Kaggle T4 GPUs for the rest. Judging 4,000 rows took about 5.9 GPU hours.
- Data, model weights and run outputs are not committed.

### Kaggle (`kaggle/`)

| File | What it does |
|---|---|
| `kaggle_model_download.ipynb` | Downloads the judge model on a CPU session |
| `build_kaggle_judge_run.py` | Packages step 4 as a Kaggle run, using the downloaded model |
| `build_kaggle_big_run.py` | Packages the scaled-up run |

Change `OWNER` (and the model notebook name) to your own first. Kaggle's image needed `torchao` uninstalled before `peft` would load. The scaled-up run also needs full-size lexicon rewards in `data/grpo_rewards/` (step 5 pointed at `data/grpo_prompts`; not re-run with the current notebook) and two earlier runs listed in `OLD_ADAPTERS`.

## Lessons learned

- **A rising training metric is not the goal.** Separation grew while preference accuracy stayed flat, so measure both.
- **Test the loss on tiny tensors.** No movement gives no signal, padding is invisible, and micro-batches add up to the full batch.
- **Check that your groups carry a signal.** If every reward in a group is equal, GRPO learns nothing from it.

**Next:** train on replies the policy writes itself.

## Credits

- The GRPO-TCR loss and training loop follow *Binary RL with GRPO-TCR*, Part 2 of Vizuara's OpenClaw-RL series. That notebook is not included here.
- Data: [`Anthropic/hh-rlhf`](https://huggingface.co/datasets/Anthropic/hh-rlhf).
- Models: [`Qwen/Qwen3-0.6B`](https://huggingface.co/Qwen/Qwen3-0.6B), [`Qwen/Qwen3-8B`](https://huggingface.co/Qwen/Qwen3-8B).
