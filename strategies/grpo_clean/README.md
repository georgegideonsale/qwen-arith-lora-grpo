# grpo_clean

Who: Tarun's recipe (sub02), rerun by George on NYU HPC with a clean prompt
What it changes from Sub02: only the prompt. `v2_plain4c` keeps the wording, format and count of `v2_plain4` but uses new numbers in the system example and the three worked examples (57 + 38, 29 * 19 - 36, 64 * 83 - 88). We checked every example and every step inside them against `validation.csv` and `test.csv`: none of them is a val or test question. The rest is sub02 unchanged: GRPO straight from the base model (no SFT), LoRA rank 1 on q, k, v, o, gate, up and down (549,888 trainable parameters), BNPO loss, beta 0, lr 1e-4 with a cosine schedule, 6 epochs, 16 questions times 8 samples per step, completions up to 128 tokens, temperature 1.0, starter reward. It trains on 1500 train rows and holds out the 300 ids in `strategies/grpo/dev_ids.txt`.
Config: `config.json` (seed 0) and `config_seed1.json` (seed 1)

## Code

`src/` is a copy of the code these runs used, kept here so later changes to the shared `src/` can't touch it. It uses the original Sub02 branch code (`src/train.py`, `src/grpo_repro.py`, `src/prompts.py`, `src/rewards.py`, `src/harness.py`) plus two things:

- `v2_plain4c` at the end of `prompts.py`
- one line in `train.py`: `py314_dill_patch()` now also runs before the `grpo_repro` branch. NYU HPC runs Python 3.14, where `datasets` breaks on dill without it. It only changes a cache key, and does nothing on Python 3.13 or older.

Only docstrings and comments differ from the files that ran (we compared the parsed code, and it matches).

The two configs are the ones the runs used, with two fields changed: `holdout` points to `../grpo/dev_ids.txt` (the same file, seen from this folder), and `expected_sha256` holds the sha of the test csv each run wrote, so the script tells you if your csv matches ours. The two configs differ only in `seed` and `expected_sha256` (the script refuses a `--seed` that isn't the config's).

## Run

From the repo root, on an A100 (it needs bf16):

```
PYTHONPATH=starter_kit python strategies/grpo_clean/src/train.py --config strategies/grpo_clean/config.json --data-dir data --out runs/grpo_clean_s0 --seed 0
PYTHONPATH=starter_kit python strategies/grpo_clean/src/train.py --config strategies/grpo_clean/config_seed1.json --data-dir data --out runs/grpo_clean_s1 --seed 1
```

`PYTHONPATH` is there because the copied `train.py` looks for `starter_kit/` next to its own folder. Each command trains, keeps the last checkpoint (558), loads it onto a fresh base model, scores val and writes `submission.csv` and `validation_metrics.json`, then compares the csv sha256 with the config. A new training run on other hardware or library builds may not give the same bytes. When we reran sub02's exact recipe on HPC, val matched the original Sub02 archive exactly but 5 of the 600 test answers came out different.

To predict from a saved checkpoint instead:

```
PYTHONPATH=starter_kit python strategies/grpo_clean/src/train.py --config strategies/grpo_clean/config.json --data-dir data --adapter <checkpoint-558 dir> --out runs/grpo_clean_reload --seed 0
```

We ran that for seed 0 in a fresh process on HPC: the csv came out byte for byte the same as the submitted one.

Seeds: 0 (submitted) and 1
GPU and time: NVIDIA A100-SXM4-40GB on NYU HPC, about 59 minutes per seed (training 3564 s and 3551 s). Python 3.14, a cu124 torch build (we didn't log the exact version) and the pins in `strategies/grpo/requirements.txt`.

## Val (300 rows) and holdout (300 train rows)

| Seed | Val | Easy | Medium | Hard | a * b - c | Holdout | Holdout a * b - c |
|---|---|---|---|---|---|---|---|
| 0 | 0.9933 | 1.00 | 1.00 | 0.98 | 0.96 | 0.9867 | 0.92 |
| 1 | 0.9900 | 1.00 | 1.00 | 0.97 | 0.94 | 0.9833 | 0.90 |

Every other shape is 1.00 on val and holdout for both seeds. Mean val over the two seeds is 0.99165. Nothing was picked on val: both seeds use the last checkpoint. Four of seed 0's six misses are in the last subtraction of `a * b - c` (a 4-digit minus 2-digit step). Seed 1 gets the same four rows wrong, with the same wrong answers, so these misses come from the recipe itself. `val_results.json` has every number.

## Kaggle

Row 5 in SUBMISSIONS.md: seed 0, public 0.98333, sha256 ed96ba14... Seed 1 wasn't submitted.

## Final deliverables (only if we pick this strategy)

- adapter: `adapter/` (checkpoint-558 of seed 0, to add)
- submission: `submission.csv` (to add)
- inference: the `--adapter` command above
- notebook that prints val accuracy overall and per difficulty and the trainable parameter count: `reproduce.ipynb` (to add)
