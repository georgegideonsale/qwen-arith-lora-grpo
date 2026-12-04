# qwen-arith-lora-grpo

Team Overfitting101's code for the NYU Tandon Deep Learning (Fall 2026) Project 2 Kaggle competition, `nyu-dl-f26-project-2`.

The task is integer arithmetic in six shapes (`a + b`, `a - b`, `a * b`, `a + b * c`, `a * b - c`, `(a - b) * c`). We keep Qwen2.5-0.5B-Instruct frozen and train LoRA adapters (at most 1,000,000 trainable parameters) with GRPO. At test time the model writes one greedy completion of at most 128 new tokens, and the starter parser (`starter_kit/reward.py`, unchanged) reads the `FINAL:` line. The score is exact match. The 600 test rows split into 180 public and 420 private.

Team: George Gideon Sale (gs4602), Tarun Kamal (tk3701), Bhagyashree Patil (bap9622).

## Results so far

Val is the 300-row `validation.csv`. We never train on it.

| Strategy | What it does | Trainable params | Val, mean of seeds | Easy / medium / hard (seed 0) | GPU, time per seed |
|---|---|---|---|---|---|
| [grpo_steps_v1](strategies/grpo_steps_v1) | step-by-step prompt, GRPO 160 steps at lr 2e-4 | 540,672 | 0.931 (0.943, 0.923, 0.927) | 1.00 / 1.00 / 0.83 | T4, ~12 min |
| [rft_clean](strategies/rft_clean) | SFT on the base model's own correct answers, then GRPO | 540,672 | pending | | |
| [tarun](strategies/tarun) | Tarun's submissions | | code not in the repo yet | | |

Per-seed numbers, per shape too, are in each strategy folder. Kaggle scores are in [SUBMISSIONS.md](SUBMISSIONS.md).

How to read them: one val row is 0.33 points, and at 93% the standard error on 300 rows is about 1.5 points. The three seeds of grpo_steps_v1 spread by 1.1 points (std), so gaps of a point or two between runs are noise. On the public board one question is 0.56 points.

## Setup

We used Python 3.13 and the library versions pinned by the course starter kit.

```
python -m venv .venv && source .venv/bin/activate    # windows: .venv\Scripts\activate
pip install torch==2.11.0    # pick the CUDA build for your machine, we had 2.11.0+cu130 on Kaggle
pip install -r requirements.txt
```

Get the data from the competition page (`kaggle competitions download -c nyu-dl-f26-project-2`) and put the csv files in `data/`. They are not in this repo. Our copies have these sha256 hashes:

```
091ec0cc4610cdcc061d90d5e816e4de31111988b66d01bc0e3e21f4ba3a10c6  data/train.csv       (1800 rows)
0c2139d34d23c79f4ba95cef71052e0a715ee4f5d57afa69df458c29d7916731  data/validation.csv  (300 rows)
f2ecb6f6767e261ddc1e568c4621814af67b9ae1ed87b235e5419ad798da5896  data/test.csv        (600 rows)
```

Training needs a CUDA GPU. Qwen2.5-0.5B-Instruct downloads from Hugging Face the first time.

Testing status: the code in this repo passed a CPU import check. The GPU smoke test of this exact copy is still pending.

## Running

Run everything from the repo root. Before a real run, a smoke run (2 GRPO steps, 16 val rows) checks the whole path in a few minutes:

```
python src/train.py --config strategies/grpo_steps_v1/config.json --out runs/smoke --smoke
```

A full run, for example seed 0 of grpo_steps_v1:

```
python src/train.py --config strategies/grpo_steps_v1/config.json --out runs/grpo_steps_v1_s0 --seed 0
```

It prints the trainable parameter count first (and stops if it is over 1,000,000). At the end it prints val accuracy overall and per difficulty, and writes `metrics.json`, `submission.csv` and `adapter/` into the `--out` folder.

Inference from a saved adapter uses the same script, so the prompt, decoding and parser are exactly the ones used in training:

```
python src/train.py --config strategies/grpo_steps_v1/config.json --adapter runs/grpo_steps_v1_s0/adapter --out runs/grpo_steps_v1_reload
```

Each strategy README lists its own commands and seeds.

## How to add your strategy

1. Copy `strategies/_template/` to `strategies/<your_name>/` and put your `config.json` there.
2. Reuse `src/`. If you need a new prompt or option, add it next to the old ones and don't change what they do.
3. Run the smoke command, then one command per seed, and fill in your README (seeds, val per difficulty, GPU, time).
4. If you submit to Kaggle, add a row to SUBMISSIONS.md with the file's sha256.

## Layout

```
README.md          this file
SUBMISSIONS.md     every Kaggle submission: date, who, file, sha256, public score
requirements.txt   pinned library versions
src/               shared code (train.py, rft_gen.py, prompts.py, rewards.py, harness.py)
starter_kit/       reward.py from the course starter kit, unchanged (prompt, parser, reward)
splits/            holdout_ids.txt: 300 fixed train ids the RFT strategy never trains on
strategies/        one folder per strategy, each with its config and README
```

## References

- Z. Shao et al. DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models (GRPO). 2024.
- E. J. Hu et al. LoRA: Low-Rank Adaptation of Large Language Models. ICLR 2022.
- Z. Yuan et al. Scaling Relationship on Learning Mathematical Reasoning with Large Language Models (rejection-sampling fine-tuning). 2023.
- E. Zelikman et al. STaR: Bootstrapping Reasoning With Reasoning. NeurIPS 2022.
- Qwen Team. Qwen2.5 Technical Report. 2024.
- Hugging Face TRL (GRPOTrainer) and PEFT.

We use no external data and no other models. Training only sees `train.csv`.
