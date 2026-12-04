# grpo_steps_v1

Who: George
What it changes from the starter baseline: the `steps_v1` prompt asks for one line per operation and then the `FINAL:` line. Its only example is the one on the competition page, (43 - 17) * 6. GRPO runs 160 steps with 8 samples per question, completions up to 128 tokens, temperature 1.0, beta 0.02, and lr 2e-4 (ten times the starter's 2e-5). Medium rows count twice and hard rows three times in the training set. LoRA rank 8 on q_proj and v_proj, 540,672 trainable parameters. It trains on all 1800 train rows with the starter reward.
Config: `config.json`

## Run

```
python src/train.py --config strategies/grpo_steps_v1/config.json --out runs/grpo_steps_v1_s0 --seed 0
python src/train.py --config strategies/grpo_steps_v1/config.json --out runs/grpo_steps_v1_s1 --seed 1
python src/train.py --config strategies/grpo_steps_v1/config.json --out runs/grpo_steps_v1_s2 --seed 2
```

Seeds run: 0, 1, 2
GPU and time per seed: Kaggle T4, about 12 minutes (training plus val and test inference)

## Val (300 rows)

| Seed | Val | Easy | Medium | Hard | a * b - c |
|---|---|---|---|---|---|
| 0 | 0.9433 | 1.00 | 1.00 | 0.83 | 0.66 |
| 1 | 0.9233 | 0.99 | 0.98 | 0.80 | 0.60 |
| 2 | 0.9267 | 1.00 | 1.00 | 0.78 | 0.56 |
| mean | 0.9311 (std 0.011) | | | | |

`val_results.json` has the full numbers per seed (every shape, invalid rate, library versions). Val has 50 rows of each shape. Over the three seeds, 59 of the 62 wrong answers are `a * b - c`, where the prompt format has the model multiply two 2-digit numbers in a single line.

`train.py` stops a run if KL stays above 0.5 for 3 log steps in a row. None of these seeds came close: seed 0 had one spike (1.8 at step 65), and KL was back to 0.07 at the next log step.

## Kaggle

Not submitted.

## Final deliverables (only if we pick this strategy)

- adapter: `adapter/` (to add)
- submission: `submission.csv` (to add)
- inference: `python src/train.py --config strategies/grpo_steps_v1/config.json --adapter strategies/grpo_steps_v1/adapter --out runs/grpo_steps_v1_reload`
- notebook that prints val accuracy overall and per difficulty and the trainable parameter count: `reproduce.ipynb` (to add)
