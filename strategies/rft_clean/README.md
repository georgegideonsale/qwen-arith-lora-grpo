# rft_clean

Who: George
What it changes from the starter baseline: before GRPO, a short SFT warm start teaches the model the step format using its own correct answers (rejection-sampling fine-tuning, RFT). The model splits 2-digit by 2-digit products into tens and ones (`67 * 99 = 67 * 90 + 67 * 9`). Then GRPO trains from that adapter at a low lr. Training uses 1500 train rows: the 300 ids in `splits/holdout_ids.txt` are held out from generation and training and only used for evaluation. LoRA rank 8 on q_proj and v_proj, 540,672 trainable parameters, starter reward.
Configs: `config_lr2e-5.json`, `config_lr5e-5.json`

## Run

1. Sample the frozen base model 8 times per train question with a few worked examples in the prompt (`gen_v4c` for all shapes, `gen_v5c` for `a * b - c` only). Only answers whose FINAL equals the train label and that show one step per operation are kept, so every kept line is the model's own text. These prompts are only used here, never at inference.

```
python src/rft_gen.py --out runs/rft_gen_v4c --prompt gen_v4c --n 8 --temp 0.8 --batch 32
python src/rft_gen.py --out runs/rft_gen_v5c --prompt gen_v5c --only-shape "N*N-N" --n 8 --temp 0.8 --batch 32
```

2. SFT then GRPO, one command per seed. The SFT step uses the rules-only `plain_v1` prompt (the same one used at inference), at most 2 kept answers per question and 300 per shape, and for `a * b - c` only answers with the split product (4 or more steps). It runs 2 epochs at lr 2e-4. GRPO then runs 160 steps and scores the model greedily every 20 steps. The adapter we keep is the best of those checkpoints.

```
python src/train.py --config strategies/rft_clean/config_lr2e-5.json --out runs/rft_clean_lr2e-5_s0 --seed 0
python src/train.py --config strategies/rft_clean/config_lr2e-5.json --out runs/rft_clean_lr2e-5_s1 --seed 1
python src/train.py --config strategies/rft_clean/config_lr2e-5.json --out runs/rft_clean_lr2e-5_s2 --seed 2
python src/train.py --config strategies/rft_clean/config_lr5e-5.json --out runs/rft_clean_lr5e-5_s0 --seed 0
```

`config_lr2e-5.json` picks the checkpoint on val + holdout together, so its val number is a bit optimistic. `config_lr5e-5.json` picks on the holdout only (`select_on`), so its val number is clean. `train.py` stops any run whose KL stays above 0.5 for 3 log steps in a row and records the step in `metrics.json`.

`metrics.json` reports the SFT-only model (`sft_only`) separately from the final SFT + GRPO model. Only SFT + GRPO counts as a result for this project, because GRPO is required.

Seeds run: to add
GPU and time per seed: to add

## Val (300 rows)

Pending.

| Config | Seed | Val | Easy | Medium | Hard | Holdout | SFT-only val |
|---|---|---|---|---|---|---|---|

## Kaggle

None from this folder yet. Row 3 in SUBMISSIONS.md is RFT v1, the earlier version of this pipeline with different generation examples.

## Final deliverables (only if we pick this strategy)

- adapter: `adapter/` (to add)
- submission: `submission.csv` (to add)
- inference: `python src/train.py --config strategies/rft_clean/<config>.json --adapter strategies/rft_clean/adapter --out runs/rft_clean_reload`
- notebook that prints val accuracy overall and per difficulty and the trainable parameter count: `reproduce.ipynb` (to add)
