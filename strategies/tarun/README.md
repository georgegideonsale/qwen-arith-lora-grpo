# Tarun — GRPO strategies

| Submission | Strategy | Source commit | Public LB | Status |
|---|---|---|---:|---|
| dl2-sub01.csv | [sub01](sub01) | d7a7f5a | 0.97222 | Historical only (prompt overlap) |
| dl2-sub02.csv | [sub02](sub02) | 698e957 | 0.98333 | Candidate; exact adapter replay and TA confirmation pending |

The shared runner is `src/train.py` with the opt-in `grpo_repro` backend in `src/grpo_repro.py`. It reuses the team's base-model loading, PEFT construction, CSV reading and starter reward/parser. New fixed prompts live in the shared `src/prompts.py`. The original training holdout IDs are preserved in `dev_ids.txt`; no other team's holdout is substituted.

Original environment: NVIDIA A100 40GB, PyTorch 2.7.1+cu126; see pinned trainer packages in `requirements.txt`. Use the original HPC environment and base-model snapshot for exact replay. The original base-model revision is not explicitly pinned in the archived run config. Data files are the original course CSVs at `data/train.csv`, `data/validation.csv` and `data/test.csv`. No dataset is included in this patch.

Both prompts use a supplied course-handout example containing a sub-step that coincides with a test question; Sub01 additionally uses a validation-product example. See each strategy README and confirm final eligibility with the TA.

The archived CSVs and validation metrics match the supplied original export manifest. The existing team RFT paths remain unchanged. GPU replay has not been performed. Each strategy README contains the exact training and reload commands; the original adapter checkpoints must be copied from the HPC before claiming reproducibility. Retraining may differ because GPU kernels and upstream model versions are not guaranteed deterministic.
