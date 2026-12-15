# qwen-arith-lora-grpo

Team Overfitting101's code for the NYU Tandon Deep Learning (Fall 2026) Project 2 Kaggle competition, `nyu-dl-f26-project-2`.

The task is integer arithmetic in six shapes (`a + b`, `a - b`, `a * b`, `a + b * c`, `a * b - c`, `(a - b) * c`). We keep Qwen2.5-0.5B-Instruct frozen and train LoRA adapters (at most 1,000,000 trainable parameters) with GRPO. At test time the model writes one greedy completion of at most 128 new tokens, and the starter parser (`starter_kit/reward.py`, unchanged) reads the `FINAL:` line. The score is exact match. The 600 test rows split into 180 public and 420 private.

Team: George Gideon Sale (gs4602), Tarun Kamal (tk3701), Bhagyashree Patil (bap9622).

This repo only holds strategies we actually submitted to Kaggle.

## Results

Val is the 300-row `validation.csv`. We never train on it.

| Strategy | What it does | Trainable params | Val | Easy / medium / hard | Public LB | GPU, time |
|---|---|---|---|---|---|---|
| [rft_v1](strategies/rft_v1) | SFT on the base model's own correct answers, then GRPO | 540,672 | 0.9767 (seed 0) | 1.00 / 1.00 / 0.93 | 0.97222 | A100, 17 min |
| [rft_clean](strategies/rft_clean) | rft_v1 with clean sampling examples and GRPO lr 2e-5 | 540,672 | 0.9767 (seed 1, optimistic) | 1.00 / 0.99 / 0.94 | 0.97777 | T4, 27 min + sampling |
| [tarun/sub01](strategies/tarun/sub01) | GRPO from the base model, LoRA rank 1 on all 7 projections, BNPO loss | 549,888 | 0.9967 (seed 0, checkpoint 279) | 1.00 / 1.00 / 0.99 | 0.97222 | A100, 71 min |
| [tarun/sub02](strategies/tarun/sub02) | sub01 with a new prompt, a cosine schedule and the last checkpoint | 549,888 | 0.9900 (seed 0) | 1.00 / 1.00 / 0.97 | 0.98333 | A100, 75 min |
| [tarun_clean](strategies/tarun_clean) | sub02 with clean numbers in the prompt's examples | 549,888 | 0.9933 (seed 0), 0.9900 (seed 1) | 1.00 / 1.00 / 0.98 | 0.98333 | A100, 59 min |
| [bhagyashree_scratchpad](strategies/bhagyashree_scratchpad) | Scratchpad SFT on train-only traces, then GRPO on train misses/hard/medium rows | 955,392 | 0.9967 (seed 42, SFT+GRPO selected) | 1.00 / 1.00 / 0.99 | Not supplied | T4, 18.7 min training |

rft_clean picked its GRPO step on val and holdout, so its val number is optimistic (its README explains). tarun/sub01 is kept for the record only, because its prompt overlaps a val question (see SUBMISSIONS.md). Per-shape and holdout numbers are in each strategy folder. Every Kaggle submission is in [SUBMISSIONS.md](SUBMISSIONS.md).

bhagyashree_scratchpad's notebook also recorded an SFT-only candidate at 1.0000 val, but selected the GRPO-trained candidate to meet the GRPO requirement. Its attached batched CSV has no supplied Kaggle upload ID or score, so it is documented as a locally generated submission-format file rather than a leaderboard submission.

How to read them: one val row is 0.33 points, and at 97% the standard error on 300 rows is about 1 point, so gaps of a point or two are noise. On the public board one question is 0.56 points.

## Setup

```
python -m venv .venv && source .venv/bin/activate    # windows: .venv\Scripts\activate
pip install torch    # a CUDA build for your machine
pip install -r requirements.txt
```

Our two RFT runs used the library versions pinned by the course starter kit (requirements.txt). rft_clean ran on Python 3.13.16 with torch 2.11.0+cu130. rft_v1 ran on Python 3.14; we didn't log its exact torch version. Tarun's runs used PyTorch 2.7.1+cu126 on an A100 (his pins are in `strategies/tarun/requirements.txt`). tarun_clean ran on NYU HPC with Python 3.14, a cu124 torch build and the same pins.

Get the data from the competition page (`kaggle competitions download -c nyu-dl-f26-project-2`) and put the csv files in `data/`. They are not in this repo. Our copies have these sha256 hashes:

```
091ec0cc4610cdcc061d90d5e816e4de31111988b66d01bc0e3e21f4ba3a10c6  data/train.csv       (1800 rows)
0c2139d34d23c79f4ba95cef71052e0a715ee4f5d57afa69df458c29d7916731  data/validation.csv  (300 rows)
f2ecb6f6767e261ddc1e568c4621814af67b9ae1ed87b235e5419ad798da5896  data/test.csv        (600 rows)
```

Training needs a CUDA GPU. Qwen2.5-0.5B-Instruct downloads from Hugging Face the first time.

Testing status: `src/` is the code that produced rft_clean, with only comments, the starter kit folder name and one unused option removed. It runs rft_v1 the same way, because the parts added after rft_v1 only switch on through config keys that rft_v1's config doesn't set. It passed a CPU import check. The GPU smoke test of this exact copy is still pending. `src/` also has Tarun's `grpo_repro` backend, which only runs when a config sets `"backend": "grpo_repro"`, so it doesn't change the RFT runs. tarun_clean keeps its own copy of the code it ran in `strategies/tarun_clean/src/`, and its config paths load from there (CPU check passed).

## Running

Run everything from the repo root. Each strategy README lists its commands in order, with seeds.

`src/train.py` prints the trainable parameter count first (and stops if it is over 1,000,000). At the end it prints val accuracy overall and per difficulty, and writes `metrics.json`, `submission.csv` and `adapter/` into the `--out` folder. Adding `--smoke` makes a quick check run: 1 SFT epoch, 2 GRPO steps and 16 val rows.

Inference from a saved adapter uses the same script with `--adapter`, so the prompt, decoding and parser are exactly the ones used in training.

Tarun's configs go through `src/grpo_repro.py` instead (same `--config`, `--out`, `--seed` and `--adapter` flags). It writes `validation_metrics.json` and `submission.csv`, and checks the csv sha256 against the config.

## How to add your strategy

1. Copy `strategies/_template/` to `strategies/<your_name>/` and put your `config.json` there.
2. Reuse `src/`. If you need a new prompt or option, add it next to the old ones and don't change what they do.
3. Run the smoke check, then one command per seed, and fill in your README (seeds, val per difficulty, GPU, time).
4. Only submitted strategies go in. Add a row to SUBMISSIONS.md with the file's sha256.

## Layout

```
README.md          this file
SUBMISSIONS.md     every Kaggle submission: date, who, file, sha256, public score
requirements.txt   pinned library versions
src/               shared code (train.py, grpo_repro.py, rft_gen.py, prompts.py, rewards.py, harness.py)
starter_kit/       reward.py from the course starter kit, unchanged (prompt, parser, reward)
splits/            holdout_ids.txt: 300 fixed train ids that rft_v1 and rft_clean never train on
strategies/        one folder per submitted strategy, each with its config and README
                   (tarun's runs hold out strategies/tarun/dev_ids.txt; tarun_clean carries its own src/)
```

## References

- Z. Shao et al. DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models (GRPO). 2024.
- E. J. Hu et al. LoRA: Low-Rank Adaptation of Large Language Models. ICLR 2022.
- Z. Yuan et al. Scaling Relationship on Learning Mathematical Reasoning with Large Language Models (rejection-sampling fine-tuning). 2023.
- E. Zelikman et al. STaR: Bootstrapping Reasoning With Reasoning. NeurIPS 2022.
- Qwen Team. Qwen2.5 Technical Report. 2024.
- Hugging Face TRL (GRPOTrainer) and PEFT.

We use no external data and no other models. Training only sees `train.csv`.
