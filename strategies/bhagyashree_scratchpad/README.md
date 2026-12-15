# bhagyashree_scratchpad

Who: Bhagyashree Patil (bap9622)

What it does: a scratchpad SFT warm start followed by GRPO.  The SFT targets are deterministic, line-by-line arithmetic traces generated only from `train.csv`; the base model is Qwen2.5-0.5B-Instruct.  The selected adapter is the GRPO-trained candidate, not the SFT-only candidate.  This was intentional to meet the GRPO requirement, even though SFT-only scored one validation question higher.

Source notebook: the supplied `main.ipynb`, cell **“Scratchpad SFT → GRPO”**.  That cell contains the training code and its inline configuration.  `config.json` is an exact transcription of the settings used, so the run’s configuration is reviewable without executing the notebook.  `predict.py` is the standalone inference script emitted by that notebook.  These files are added alongside the existing repository structure; no shared source file was changed.

## Method

The notebook first builds one exact trace per `train.csv` expression.  A trace has one arithmetic operation per line, splits multi-digit products into place-value partial products, carries the reduced expression forward, and ends in `FINAL: <integer>`.  All 1,800 train rows produced a trace whose computed value matched the supplied train answer.  The SFT loss masks the prompt and trains only on the trace completion.

SFT runs for five epochs and keeps the best epoch by validation accuracy.  GRPO then runs for up to 15 minutes on a 320-prompt pool: each SFT train miss appears twice, with hard and medium train examples filling the remaining slots.  The reward is 1.0 for an exact parsed final answer, 0.1 for a parsed wrong answer, and 0.0 for no parsed answer.  Validation is used for model selection/checkpointing, never as training data.

The system prompt for training and inference is:

```
Solve the integer arithmetic problem step by step concisely, following standard order of operations.
Show every intermediate calculation clearly. For two-digit multiplication, split numbers into tens and ones before adding.
End your response with a separate final line in the exact format:
FINAL: <integer>
```

## Run

The recorded run used seed **42** on a Tesla T4 in fp16.  It took 9.8 minutes for SFT and 8.9 minutes for GRPO (27.8 minutes through training; 57.4 minutes including batched and one-at-a-time inference checks).

The original notebook expects the competition CSVs at `/content/drive/MyDrive/project2_data/` and writes to `/content/drive/MyDrive/project2_outputs_final/`.  Its execution order is the training cell in `main.ipynb`, then the emitted `predict.py` for adapter reload inference.

## Val (300 rows)

| Candidate | Overall | Easy | Medium | Hard | Trainable parameters |
|---|---:|---:|---:|---:|---:|
| Scratchpad SFT, epoch 4 (not selected) | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 955,392 |
| Scratchpad SFT + GRPO (selected) | 0.9967 | 1.0000 | 1.0000 | 0.9900 | 955,392 |

The selected adapter missed one hard validation row: `48 * 64 - 67`; it generated `2905` rather than `3005`.  Its train accuracy was 0.9983 (easy 1.00, medium 1.00, hard 0.995).  `validation_metrics.json` is the recorded candidate summary.

## Earlier polish run in the supplied notebook

The preceding **“GRPO fine-tune”** cell in `main.ipynb` is a separate earlier run, not the selected scratchpad adapter above.  It starts from the best saved existing adapter, uses seed 101, builds a 320-row polish set from four copies of the 55 train misses plus sampled solved rows, and performs 80 GRPO steps.  Its final validation result was **0.9800 overall** (easy 0.9900, medium 0.9800, hard 0.9700).  The notebook’s recorded paths are `project2_outputs_main/polish_adapter` and `project2_outputs_main/final_adapter`; their adapter files were not among the supplied artifacts, so they are not represented as reproducible files here.

## Batched submissions

“Batched” changes inference throughput, not the model recipe: it generates 16 test prompts at once with left padding, greedy decoding, and the same prompt/parser as the one-at-a-time `predict.py` script.  The notebook checked the resulting batched CSV against `predict.py` and reported **0 differing answers of 600**.  The attached `submission_batched (1).csv` is a valid 600-row submission-format file (SHA-256 `4b6401ac252e880d7918fc1a30f52f7c1e2564c6db43f0bbc5f27abb3386fabb`) and scored **0.98333** on the public leaderboard.  No Kaggle upload ID or submission time was supplied.

Two locally available batched files were compared directly:

| File | SHA-256 | Difference from `submission_batched (1).csv` |
|---|---|---:|
| `submission_batched.csv` | `6a40c68a2145965c87b81fea45199b21897bf03ac013f399348ab2e373e9a223` | 3 answers |
| `submission_batched (1).csv` | `4b6401ac252e880d7918fc1a30f52f7c1e2564c6db43f0bbc5f27abb3386fabb` | 0 answers |

The three changed rows are `test_0195` (`6749` → `6739`), `test_0384` (`702` → `602`), and `test_0387` (`1828` → `1728`), where the arrow points from `submission_batched.csv` to `submission_batched (1).csv`.  The provided artifacts do not establish which checkpoint/run produced the earlier file, so this record does not attribute those three changes to a specific training change.

## Adapter files

The recorded selected-adapter directory is `/Users/bhagyashreepatil/Downloads/project2_outputs_final/final_adapter/`.  Its files are `adapter_model.safetensors` (3.7 MB; SHA-256 `a8fa29cfb80694d96cc2012c68c70675a11ddfcb5709e2a12fa0c45ce2d2950f`) and `adapter_config.json` (SHA-256 `fba320b819ddc8878ee8341e3d64e2ba8c4ad212c72dafbea46e778d33ec8188`), plus tokenizer files.  The adapter weights are intentionally not copied into this repository by this documentation-only addition; `adapter_config.json` here records the architecture.  The notebook also saved the SFT candidate at `cand_scratchpad_sft_grpo/`; its adapter config and weight file have the same recorded hashes as the selected adapter.

LoRA targets `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, and `down_proj`.  Attention projections use rank 4 / alpha 8; `gate_proj`, `up_proj`, and `down_proj` override this to rank 1 / alpha 2.  There are **955,392 trainable LoRA parameters**, under the 1,000,000 limit.

## Files in this folder

- `config.json` — transcribed notebook configuration for the selected run.
- `validation_metrics.json` — recorded validation and train metrics for both candidates.
- `adapter_config.json` — the recorded PEFT adapter architecture.
- `predict.py` — notebook-emitted adapter inference script.

