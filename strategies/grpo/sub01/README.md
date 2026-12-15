# Sub01 — GRPO with worked examples (steps_demo2)

Who: Tarun
Source training commit: `d7a7f5a`, checkpoint-279.
What it changes from starter: LoRA rank 1 on q/k/v/o and gate/up/down (549,888 trainable parameters), BNPO loss, beta=0, 6 epochs, 16 questions × 8 samples per step, constant_with_warmup learning-rate scheduler and fixed worked-example prompt.
Config: `config.json`; original HPC config and command in `original_config.json` and `command.txt` (we cut the output folder in `out` down to `runs/...`).

**Historical only; not recommended for final selection.** The original system prompt contains the product of a validation question. The supplied handout example also contains a sub-step matching a test question. Preserve as an audit record; do not use to select a final submission.

## Run

From repository root on a CUDA A100 with the original pinned environment (see ../README.md):

```bash
python src/train.py --config strategies/grpo/sub01/config.json --out runs/grpo_sub01_s0 --seed 0
```

This trains and then reloads checkpoint-279 onto a fresh base for validation and greedy test prediction. It writes `submission.csv`, `validation_metrics.json` and prints the actual SHA-256. A mismatch is reported as an error, not treated as a reproduction.

For the original checkpoint (retrieve from HPC; not included yet):

```bash
python src/train.py --config strategies/grpo/sub01/config.json --adapter strategies/grpo/sub01/adapter --out runs/grpo_sub01_reload --seed 0
```

Seeds run: 0. GPU: one A100 40GB. Original run wall time including evaluation of multiple checkpoints: 71m 17s.

## Val (300 rows; archived original result, not rerun here)

| Seed | Val | Easy | Medium | Hard |
|---|---:|---:|---:|---:|
| 0 | 99.67% | 100% | 100% | 99% |

## Kaggle

Row 1 in SUBMISSIONS.md: dl2-sub01.csv; public 0.97222. The included `submission.csv` is a byte-for-byte archive of the original predictions.

SHA-256: `9fefd12513328b52757fdf718a4e064ff4b909285dd602d716b96a2073f49d4e`.

## Final deliverables

The original adapter weights are not in this archive. Put the exact checkpoint in `adapter/` and run the notebook `reproduce.ipynb` (or the inference command above) before any final selection. Original archived metrics and CSV hashes are verified, but inference has not yet been rerun.
