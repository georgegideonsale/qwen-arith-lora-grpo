# Tarun — sub03 (v3_always, SFT + GRPO)

Who: Tarun

Source: SFT commit `48e9e85`, run s7-sft-seed1; GRPO commit `86990c9`, run w7-grpo-seed1, final adapter (identical predictions to checkpoint-558).

What it changes from starter: rank-1 LoRA on all seven attention/MLP projections (549,888 trainable parameters). SFT on verified worked solutions of train-minus-dev questions, with the hard a*b-e template repeated twice, followed by BNPO GRPO with the Sub02 recipe (16 questions × 8 generations, six epochs, cosine schedule, no KL term), using the fixed v3_always prompt. Subtractions in the a*b-e working always borrow a hundred and restore the carry, avoiding a borrow comparison.

Config: `config.json` (portable shared runner), `original_config.json` and `command.txt` (HPC GRPO records with relative paths), `sft_config.json` and `sft_command.txt` (HPC SFT records with relative paths).

## Run

From the repo root, using the original pinned CUDA environment (see ../README.md):

```bash
python src/train.py --config strategies/tarun/sub03/config.json --out runs/tarun_sub03_s1 --seed 1
```

This runs SFT for 327 steps (3 epochs, cosine LR 2e-4, batch 16, micro-batch 8, completion-only loss) and then GRPO for 558 steps (6 epochs, cosine LR 1e-4, micro-batch 16, gradient accumulation 8). The 1,500 training questions and original holdout IDs are shared by both stages; the SFT generator verifies each solution against its training label. The final GRPO adapter is reloaded for greedy inference (128 new tokens maximum).

To evaluate just the SFT stage after the training command, run:

```bash
python -m src.evaluate --adapter runs/tarun_sub03_s1/sft/adapter --prompt v3_always --splits validation --batch 32 --dtype bf16 --max-new-tokens 128 --out runs/tarun_sub03_sft_eval
```

To reload the included adapter through the shared training runner:

```bash
python src/train.py --config strategies/tarun/sub03/config.json --adapter strategies/tarun/sub03/adapter --out runs/tarun_sub03_reload --seed 1
```

The two train.py commands write the CSV, validation metrics, and SHA-256; a full run fails if the hash differs from the archived submission.

Seed submitted: 1. GPU: one A100 40GB for each stage. Original training-only time: SFT 128 s; GRPO 5,871 s. HPC command-record elapsed times (including other run work): SFT 934 s; GRPO 7,576 s.

## Val (300 rows; archived result, not rerun here)

| Seed | Val | Easy | Medium | Hard |
|---|---:|---:|---:|---:|
| 1 | 99.00% | 100% | 100% | 97% |

SFT alone (seed 1): 293/300 validation, 591/600 combined dev + validation. After GRPO: 297/300 validation, 596/600 combined. Seed 0's GRPO run achieved 591/600 combined; the two-seed mean moved from 593 to 593.5 correct out of 600 after GRPO. There is no demonstrated robust gain across seeds.

## Kaggle

Row 6 in SUBMISSIONS.md: dl2-sub03.csv, uploaded 2026-12-11 22:36:21 UTC; public score 0.98888 (178/180), private 0.99047 (416/420). The CSV here matches the original archived export MD5 and SHA-256.

SHA-256: `0c6b368fded0f2a51e252f90c7f04706b9bb4aec0ad3f9ffcdfc002a6995983e`

MD5: `08a2214c7a2200d4b6fab240c8236a69`

We submitted Sub03 as an alternative to Sub02 even though it fell short of our planned improvement threshold and a check of prediction disagreements flagged it. It scored one question higher on the public split and one lower on the private split.

## Training data and eligibility

The worked-solution script is used ONLY on the training split, never on validation or test. The fixed prompt uses the handout's 47 + 38 and two training questions outside dev (train_0224 and train_0448). The original experiment notes report overlap checks for this prompt family. The course professor, Chinmay H, confirmed in #all-nyu-dl-f26 on 2026-12-11 that scripted SFT targets based on provided training data are acceptable provided there is no test-set leakage. The GRPO reward remains the original starter reward.

## Original adapter and evaluator

The [adapter](adapter) and [CSV](submission.csv) are included. To use the original inference script, run the command below or [the GPU notebook](reproduce.ipynb). See [setup and data](../README.md). The [executed analysis](../results.ipynb) reports archived measurements, not a new GPU run.

```bash
python strategies/tarun/verify.py --replay sub03
```
