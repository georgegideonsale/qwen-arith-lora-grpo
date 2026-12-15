# qwen-arith-lora-grpo

Team Overfitting101's code for the NYU Tandon Deep Learning (Fall 2026) Project 2 Kaggle competition, `nyu-dl-f26-project-2`.

The task is integer arithmetic in six shapes (`a + b`, `a - b`, `a * b`, `a + b * c`, `a * b - c`, `(a - b) * c`). We keep Qwen2.5-0.5B-Instruct frozen and train LoRA adapters (at most 1,000,000 trainable parameters) with GRPO. At test time the model writes one greedy completion of at most 128 new tokens, and the starter parser (`starter_kit/reward.py`, unchanged) reads the `FINAL:` line. The score is exact match. The 600 test rows split into 180 public and 420 private.

Team: George Gideon Sale (gs4602), Tarun Kamal (tk3701), Bhagyashree Patil (bap9622).

## Reproduce the results

The team's reported private score was **0.99285 (417/420)**. Two uploads matched it. [SUBMISSIONS.md](SUBMISSIONS.md) distinguishes the team score from individual uploads.

- [Executed results notebook](strategies/grpo/results.ipynb): parameter counts, validation results, the SFT-only comparison, reward curves and example completions. It analyzes the original run logs, not a new GPU run.
- **Sub02, GRPO** (417/420 private): [checkpoint](strategies/grpo/sub02/adapter) · [submitted CSV](strategies/grpo/sub02/submission.csv) · [training and prompt disclosure](strategies/grpo/sub02).
- **Sub03, SFT + GRPO** (416/420 private): [checkpoint](strategies/grpo/sub03/adapter) · [submitted CSV](strategies/grpo/sub03/submission.csv) · [training](strategies/grpo/sub03).
- [Original inference script](src/evaluate.py) · [setup, baselines and hidden-set instructions](strategies/grpo).

From the repository root, run `python3 strategies/grpo/verify.py` to check the archived files without a GPU, extra packages or competition data. For fresh inference only, after the [GPU setup](strategies/grpo), run `python strategies/grpo/verify.py --replay both`. This checks both regenerated CSV hashes and validation metrics without retraining.

## Results

Val is the 300-row `validation.csv`. We never train on it.

| Strategy | What it does | Trainable params | Val | Easy / medium / hard | Public LB | GPU, time |
|---|---|---|---|---|---|---|
| [rft_v1](strategies/rft_v1) | SFT on the base model's own correct answers, then GRPO | 540,672 | 0.9767 (seed 0) | 1.00 / 1.00 / 0.93 | 0.97222 | A100, 17 min |
| [rft_clean](strategies/rft_clean) | rft_v1 with clean sampling examples and GRPO lr 2e-5 | 540,672 | 0.9767 (seed 1, optimistic) | 1.00 / 0.99 / 0.94 | 0.97777 | T4, 27 min + sampling |
| [Sub01 · GRPO](strategies/grpo/sub01) | GRPO from the base model, LoRA rank 1 on all 7 projections, BNPO loss | 549,888 | 0.9967 (seed 0, checkpoint 279) | 1.00 / 1.00 / 0.99 | 0.97222 | A100, 71 min |
| [Sub02 · GRPO + cosine](strategies/grpo/sub02) | sub01 with a new prompt, a cosine schedule and the last checkpoint | 549,888 | 0.9900 (seed 0) | 1.00 / 1.00 / 0.97 | 0.98333 | A100, 75 min |
| [grpo_clean](strategies/grpo_clean) | sub02 with clean numbers in the prompt's examples | 549,888 | 0.9933 (seed 0), 0.9900 (seed 1) | 1.00 / 1.00 / 0.98 | 0.98333 | A100, 59 min |
| [Sub03 · SFT + GRPO](strategies/grpo/sub03) | SFT on worked training solutions, then GRPO with a new prompt | 549,888 | 0.9900 (seed 1) | 1.00 / 1.00 / 0.97 | 0.98888 | A100, 2 min SFT + 98 min GRPO (training only) |
| [bhagyashree_scratchpad](strategies/bhagyashree_scratchpad) | Scratchpad SFT on train-only traces, then GRPO on train misses/hard/medium rows | 955,392 | 0.9967 (seed 42, SFT+GRPO selected) | 1.00 / 1.00 / 0.99 | 0.98333 | T4, 18.7 min training |

rft_clean picked its GRPO step on val and holdout, so its val number is optimistic (its README explains). Sub01 is kept for the record only, because its prompt overlaps a val question (see SUBMISSIONS.md). See the individual strategy folders for detailed metrics. The upload history is in [SUBMISSIONS.md](SUBMISSIONS.md).

bhagyashree_scratchpad's notebook also recorded an SFT-only candidate at 1.0000 val, but selected the GRPO-trained candidate to meet the GRPO requirement.

How to read them: one val row is 0.33 points, and at 97% the standard error on 300 rows is about 1 point, so gaps of a point or two are noise. On the public board one question is 0.56 points.

## Setup

```
python -m venv .venv && source .venv/bin/activate    # windows: .venv\Scripts\activate
pip install torch    # a CUDA build for your machine
pip install -r requirements.txt
```

Our two RFT runs used the library versions pinned by the course starter kit (requirements.txt). rft_clean ran on Python 3.13.16 with torch 2.11.0+cu130. rft_v1 ran on Python 3.14; we didn't log its exact torch version. Sub01–Sub03 used PyTorch 2.7.1+cu126 on an A100 (package versions are in `strategies/grpo/requirements.txt`). grpo_clean ran on NYU HPC with Python 3.14, a cu124 torch build and the same pins.

Get the data from the competition page (`kaggle competitions download -c nyu-dl-f26-project-2`) and put the csv files in `data/`. They are not in this repo. Our copies have these sha256 hashes:

```
091ec0cc4610cdcc061d90d5e816e4de31111988b66d01bc0e3e21f4ba3a10c6  data/train.csv       (1800 rows)
0c2139d34d23c79f4ba95cef71052e0a715ee4f5d57afa69df458c29d7916731  data/validation.csv  (300 rows)
f2ecb6f6767e261ddc1e568c4621814af67b9ae1ed87b235e5419ad798da5896  data/test.csv        (600 rows)
```

Training needs a CUDA GPU. Qwen2.5-0.5B-Instruct downloads from Hugging Face the first time.

Testing status: the RFT path in `src/` is the code that produced rft_clean, with only comments, the starter kit folder name and one unused option removed. It runs rft_v1 the same way, because the parts added after rft_v1 only switch on through config keys that rft_v1's config doesn't set. It passed a CPU import check. The GPU smoke test of this exact copy is still pending. `src/` also has the `grpo_repro` backend, which only runs when a config sets `"backend": "grpo_repro"`, so it doesn't change the RFT runs. grpo_clean keeps its own copy of the code it ran in `strategies/grpo_clean/src/`, and its config paths load from there (CPU check passed).

## Running

Run everything from the repo root. Each strategy README lists its commands in order, with seeds.

`src/train.py` prints the trainable parameter count first (and stops if it is over 1,000,000). At the end it prints val accuracy overall and per difficulty, and writes `metrics.json`, `submission.csv` and `adapter/` into the `--out` folder. Adding `--smoke` makes a quick check run: 1 SFT epoch, 2 GRPO steps and 16 val rows.

For the RFT strategies, inference from a saved adapter uses the same script with `--adapter`, so the prompt, decoding and parser are exactly the ones used in training.

The Sub01–Sub03 configs go through `src/grpo_repro.py` instead (same `--config`, `--out`, `--seed` and `--adapter` flags). It writes `validation_metrics.json` and `submission.csv`, and checks the csv sha256 against the config.

## How to add your strategy

1. Copy `strategies/_template/` to `strategies/<method>/` and put your `config.json` there.
2. Reuse `src/`. If you need a new prompt or option, add it next to the old ones and don't change what they do.
3. Run the smoke check, then one command per seed, and fill in your README (seeds, val per difficulty, GPU, time).
4. Only submitted strategies go in. Add a row to SUBMISSIONS.md with the file's sha256.

## Layout

```
README.md          this file
SUBMISSIONS.md     Kaggle upload history and private results
requirements.txt   pinned library versions
src/               training, prompts, rewards and evaluation (train.py, evaluate.py)
starter_kit/       reward.py from the course starter kit, unchanged (prompt, parser, reward)
splits/            holdout_ids.txt: 300 fixed train ids that rft_v1 and rft_clean never train on
strategies/        one folder per submitted strategy, each with its config and README
                   (Sub01–Sub03 hold out strategies/grpo/dev_ids.txt; grpo_clean carries its own src/)
```

## References

- Z. Shao et al. DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models (GRPO). 2024.
- E. J. Hu et al. LoRA: Low-Rank Adaptation of Large Language Models. ICLR 2022.
- Z. Yuan et al. Scaling Relationship on Learning Mathematical Reasoning with Large Language Models (rejection-sampling fine-tuning). 2023.
- E. Zelikman et al. STaR: Bootstrapping Reasoning With Reasoning. NeurIPS 2022.
- Qwen Team. Qwen2.5 Technical Report. 2024.
- Hugging Face TRL (GRPOTrainer) and PEFT.

We use no external data and no other models. Training only sees `train.csv`.

## Code attribution

The NYU Deep Learning Fall 2026 Project 2 starter kit provides the parser, reward, starter prompt and baseline. The Sub01–Sub03 experiments used Anthropic Claude for coding assistance. OpenAI ChatGPT assisted with integration, verification code, notebook analysis and documentation. These tools are not part of inference. The SFT targets in Sub03 are generated locally from the supplied training data only.
