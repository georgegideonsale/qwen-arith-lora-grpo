# rft_clean

Who: George
What it changes from rft_v1: the same pipeline (SFT on the base model's own correct stepped answers, then GRPO), with two changes. The worked examples in the sampling prompts are new and script-checked (`gen_v4c`, `gen_v5c` in `src/prompts.py`): no example or sub-step is a train, val or test question. GRPO runs at lr 2e-5 instead of 2e-4. The rest matches rft_v1: 160 GRPO steps, 8 samples per question, completions up to 128 tokens, temperature 1.0, beta 0.02, medium rows twice and hard rows three times, LoRA rank 8 on q_proj and v_proj (540,672 trainable parameters), starter reward. Training uses 1500 train rows; the 300 ids in `splits/holdout_ids.txt` never enter generation or training.
Config: `config.json`

## Run

1. Sample the frozen base model on the 1500 train rows and keep only answers whose FINAL equals the train label and that show one step per operation. Every kept line is the model's own text. `gen_v4c` covers all shapes (8 samples per question). `gen_v5c` only covers `a * b - c` (16 samples per question). In our run this kept 3,097 answers from gen_v4c and 1,155 from gen_v5c.

```
python src/rft_gen.py --out runs/rft_gen_v4c --prompt gen_v4c --n 8 --temp 0.8 --batch 32
python src/rft_gen.py --out runs/rft_gen_v5c --prompt gen_v5c --only-shape "N*N-N" --n 16 --temp 0.8 --batch 32
```

2. SFT then GRPO, seed 1. SFT uses the rules-only `plain_v1` prompt (the same one used at inference), at most 2 kept answers per question and 300 per shape, and for `a * b - c` only split-product answers (4 or more steps). It ran 2 epochs at lr 2e-4: 1084 examples, 136 steps. During GRPO the run scores val and holdout every 20 steps and keeps the adapter with the most right answers on both together. It kept step 100.

```
python src/train.py --config strategies/rft_clean/config.json --out runs/rft_clean_s1 --seed 1
```

3. Our submitted csv is the one step 2 writes. Loading the saved adapter onto a fresh base model gives the same 600 test answers (we checked on a Kaggle T4, the two csv files are identical):

```
python src/train.py --config strategies/rft_clean/config.json --adapter runs/rft_clean_s1/adapter --out runs/rft_clean_reload
```

Seed: 1 (generation used its default seed 0)
GPU and time: Kaggle T4. Generation took 19 minutes (gen_v4c) and 9 minutes (gen_v5c) on two GPUs at once, then step 2 took 27 minutes. Python 3.13.16, torch 2.11.0+cu130, plus the starter kit pins.

## Val (300 rows) and holdout (300 train rows)

| | Val | Easy | Medium | Hard | a * b | a * b - c | Holdout | Holdout a * b - c |
|---|---|---|---|---|---|---|---|---|
| SFT only (before GRPO) | 0.9767 | 1.00 | 0.99 | 0.94 | 0.98 | 0.88 | 0.9767 | 0.90 |
| SFT + GRPO (submitted) | 0.9767 | 1.00 | 0.99 | 0.94 | 0.98 | 0.88 | 0.9867 | 0.94 |

Every other shape is 1.00 on val. Both numbers are optimistic, because the kept step was picked on val and holdout together. Steps 100 to 160 all scored the same (val 0.9767, holdout 0.9867), so the pick made little difference in this run. GRPO left val unchanged and raised the holdout by 3 rows, which is within noise for one seed. `val_results.json` has every number, including the score at each 20-step check.

## Kaggle

Row 4 in SUBMISSIONS.md: public 0.97777, sha256 6eef42aa...

## Final deliverables (only if we pick this strategy)

- adapter: `adapter/` (to add)
- submission: `submission.csv` (to add)
- inference: `python src/train.py --config strategies/rft_clean/config.json --adapter strategies/rft_clean/adapter --out runs/rft_clean_reload`
- notebook that prints val accuracy overall and per difficulty and the trainable parameter count: `reproduce.ipynb` (to add)
