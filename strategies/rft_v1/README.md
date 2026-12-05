# rft_v1

Who: George
What it changes from the starter baseline: before GRPO, a short SFT warm start teaches the model a step format using its own correct answers (rejection-sampling fine-tuning, RFT). For `a * b - c` it splits the 2-digit by 2-digit product into tens and ones (`31 * 27 = 31 * 20 + 31 * 7`). Then GRPO runs 160 steps at lr 2e-4 with 8 samples per question, completions up to 128 tokens, temperature 1.0 and beta 0.02. Medium rows count twice and hard rows three times. LoRA rank 8 on q_proj and v_proj, 540,672 trainable parameters, starter reward. Training uses 1500 train rows: the 300 ids in `splits/holdout_ids.txt` never enter generation or training and are only used for evaluation.
Config: `config.json`

## Run

1. Sample the frozen base model on the 1500 train rows and keep only answers whose FINAL equals the train label and that show one step per operation. Every kept line is the model's own text. `gen_v4` covers all shapes (8 samples per question). `gen_v5_mul` only covers `a * b - c` (16 samples per question). These two prompts are only used here, never for training prompts or at inference.

```
python src/rft_gen.py --out runs/rft_gen_v4 --prompt gen_v4 --n 8 --temp 0.8 --batch 32
python src/rft_gen.py --out runs/rft_gen_v5mul --prompt gen_v5_mul --only-shape "N*N-N" --n 16 --temp 0.8 --batch 32
```

2. SFT then GRPO, seed 0. SFT uses the rules-only `plain_v1` prompt (the same one used at inference), at most 2 kept answers per question and 300 per shape, and for `a * b - c` only split-product answers (4 or more steps). It runs 2 epochs at lr 2e-4, which came to 1094 examples and 138 steps in our run.

```
python src/train.py --config strategies/rft_v1/config.json --out runs/rft_v1_s0 --seed 0
```

3. Our submitted csv comes from loading the saved adapter onto a fresh base model:

```
python src/train.py --config strategies/rft_v1/config.json --adapter runs/rft_v1_s0/adapter --out runs/rft_v1_reload
```

Seed: 0 (one seed)
GPU and time: NYU HPC A100 40GB, 17 minutes for step 2. Python 3.14 with the starter kit pins; the exact torch version (a cu124 build) wasn't logged.
Sampling in step 1 isn't bit-exact across machines, so a rerun gets a slightly different SFT set and may not give the same numbers.

## Val (300 rows) and holdout (300 train rows)

| | Val | Easy | Medium | Hard | a * b - c | Holdout | Holdout a * b - c |
|---|---|---|---|---|---|---|---|
| SFT only (before GRPO) | 0.9833 | | | | 0.92 | 0.9833 | 0.94 |
| SFT + GRPO (submitted) | 0.9767 | 1.00 | 1.00 | 0.93 | 0.86 | 0.98 | 0.90 |

Every other shape is 1.00 on val after GRPO. On the holdout, `a * b` is 0.98 and the rest are 1.00. `val_results.json` has all the numbers. With one seed, the gap between SFT only and SFT + GRPO is 2 val rows, so it's within noise. The project requires GRPO, so the SFT + GRPO model is the one we submitted.

## Kaggle

Row 3 in SUBMISSIONS.md: public 0.97222, sha256 fcc8c449...

The sampling prompts `gen_v4` and `gen_v5_mul` are in `src/prompts.py` exactly as they ran. After submitting, we found that two sub-steps in their worked examples, 31 * 7 and 89 * 4, are test questions. They only appear in the sampling prompt, never in a training prompt or at inference. Because of that, this run isn't one of our final picks.
