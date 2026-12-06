# Tarun — sub02 (v2_plain4)

Who: Tarun
Source training commit: `698e957`, checkpoint-558.
What it changes from starter: LoRA rank 1 on q/k/v/o and gate/up/down (549,888 trainable parameters), BNPO loss, beta=0, 6 epochs, 16 questions × 8 samples per step, cosine learning-rate scheduler and fixed worked-example prompt.
Config: `config.json`; HPC config and command as Tarun ran them in `original_config.json` and `command.txt` (we cut the output folder in `out` down to `runs/...`).

**Final-candidate status: pending exact inference reproduction.** The revised prompt removes the validation-product overlap. The course handout's worked example still contains a sub-step matching a test question, as documented in the original notes; disclose this to the TA and confirm eligibility before final selection.

## Run

From repository root on a CUDA A100 with the original pinned environment (see ../README.md):

```bash
python src/train.py --config strategies/tarun/sub02/config.json --out runs/tarun_sub02_s0 --seed 0
```

This trains and then reloads checkpoint-558 onto a fresh base for validation and greedy test prediction. It writes `submission.csv`, `validation_metrics.json` and prints the actual SHA-256. A mismatch is reported as an error, not treated as a reproduction.

For the original checkpoint (retrieve from HPC; not included yet):

```bash
python src/train.py --config strategies/tarun/sub02/config.json --adapter strategies/tarun/sub02/adapter --out runs/tarun_sub02_reload --seed 0
```

Seeds run: 0. GPU: one A100 40GB. Original run wall time including evaluation of multiple checkpoints: 75m 28s.

## Val (300 rows; archived original result, not rerun here)

| Seed | Val | Easy | Medium | Hard |
|---|---:|---:|---:|---:|
| 0 | 99.00% | 100% | 100% | 97% |

## Kaggle

Row 2 in SUBMISSIONS.md: dl2-sub02.csv; public 0.98333. The included `submission.csv` is a byte-for-byte archive of the original predictions.

SHA-256: `3cafce265cb52af0e2bea324b44ada79ad6eed79e6ce98940820ba40e41799cf`.

## Final deliverables

The original adapter weights are not in this archive. Put the exact checkpoint in `adapter/` and run the notebook `reproduce.ipynb` (or the inference command above) before any final selection. Original archived metrics and CSV hashes are verified, but inference has not yet been rerun.
