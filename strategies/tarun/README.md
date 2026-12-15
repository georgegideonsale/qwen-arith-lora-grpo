# Tarun · Arithmetic with rank-one LoRA

[Executed analysis](results.ipynb) · [Kaggle results](../../SUBMISSIONS.md) · [Evaluator](../../src/evaluate.py)

| Run | Seed | Original code | Validation | Easy / medium / hard | Public | Private |
|---|---:|---|---:|---|---:|---:|
| [Sub01](sub01), historical only | 0 | d7a7f5a | 299/300 | 100 / 100 / 99 | 0.97222 | 0.97857 |
| [Sub02](sub02), GRPO from base | 0 | 698e957 | 297/300 | 100 / 100 / 97 | 0.98333 | 0.99285 |
| [Sub03 SFT only](sub03/sft) | 1 | 48e9e85 | 293/300 | 100 / 99 / 94 | — | — |
| [Sub03](sub03), SFT then GRPO | 1 | 86990c9 | 297/300 | 100 / 100 / 97 | 0.98888 | 0.99047 |

The three difficulty columns are counts out of 100. Each adapter has 549,888 trainable parameters. Sub03 gained four validation answers after GRPO for seed 1. It beat Sub02 by one public answer but missed one more private answer. Neither comparison establishes a consistent gain across seeds.

**Prompt overlap.** Sub01 uses a validation example; it is not a final candidate. Sub02 removes that example, but our decomposition of the handout problem still includes a product found in the test split. See [the disclosure](../../SUBMISSIONS.md). George's [tarun_clean](../tarun_clean) changes the worked-example numbers while keeping the Sub02 recipe: seed 0 got 298/300 versus 297/300. The environments differed, and a one-question gap is small.

## Inspect the archived results on CPU

From the repository root:

```bash
python3 strategies/tarun/verify.py
```

This uses only the standard library. It checks hashes, reads both LoRA weight headers, checks both 600-row CSVs and recomputes the validation breakdown from saved outcomes. The notebook also plots the 558 logged rewards per run. To rerun the analysis, install `pip install -r strategies/tarun/requirements-analysis.txt` and open `strategies/tarun/results.ipynb` in Jupyter. This does not load a model.

## Replay the original adapters without retraining

Use a separate environment for these runs. Original hardware: A100 40 GB, PyTorch 2.7.1+cu126. The example below is for Linux with a compatible NVIDIA driver. Supply the official `data/validation.csv` and `data/test.csv` from the competition (see [data hashes](../../README.md#setup)). The training runner (including its optional reload mode) also needs `data/train.csv`. The base model downloads from Hugging Face on first use.

```bash
python3 -m venv .venv-tarun
source .venv-tarun/bin/activate
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r strategies/tarun/requirements.txt
python strategies/tarun/verify.py --replay both
```

Use `--replay sub02` or `--replay sub03` for one adapter. The equivalent GPU notebooks are [Sub02](sub02/reproduce.ipynb) and [Sub03](sub03/reproduce.ipynb). Each replay writes into a new folder under `runs/`. It fails if the test CSV hash or validation breakdown differs. The base-model revision was not pinned, so keep track of the local snapshot and library versions when comparing runs.

[The original evaluator](../../src/evaluate.py) is identical across both source runs. [Its support module](../../src/common.py) uses the team's prompt registry and course parser. The original script’s docstring shows an exploratory prompt called `steps` that is not registered in this repository. Use the following commands to run the submitted prompts directly. It writes `test_predictions.csv` (the submission), metrics and traces for each run.

```bash
python -m src.evaluate --adapter strategies/tarun/sub02/adapter --prompt v2_plain4 --splits validation test --batch 32 --dtype bf16 --max-new-tokens 128 --out runs/sub02_eval
python -m src.evaluate --adapter strategies/tarun/sub03/adapter --prompt v3_always --splits validation test --batch 32 --dtype bf16 --max-new-tokens 128 --out runs/sub03_eval
```

For a **fresh hidden set**, use a CSV with `id,expression`. No labels or fixed row count are needed. Replace the example input path below. To run Sub03 instead, change both the adapter and prompt to the pair above.

```bash
python -m src.evaluate --adapter strategies/tarun/sub02/adapter --prompt v2_plain4 --splits /path/to/hidden.csv --batch 32 --dtype bf16 --max-new-tokens 128 --out runs/hidden_sub02
```

## Training and baselines

See [Sub02](sub02) and [Sub03](sub03) for the full commands, seeds and configs. The shared `src/train.py` dispatches to `src/grpo_repro.py`. Only Sub03 first runs `src/sft_repro.py`. Both hold out the same 300 training IDs in `dev_ids.txt`. Validation rows never enter training. The SFT-only archive contains metrics rather than an intermediate adapter; the Sub03 training command rebuilds that stage. Retraining is not guaranteed to produce identical weights.

For the frozen base and supplied 150-step GRPO baseline, use the course starter package's unmodified `baseline.py` and adjacent `reward.py`. Replace the example path with your extracted starter directory. Both were evaluated with the starter prompt. The original experiment log reports 46.00% validation for each; per-row baseline exports are not included here.

```bash
python -m src.evaluate --prompt starter --splits validation --out runs/base
python /path/to/starter/baseline.py train --data data/train.csv --steps 150 --seed 42 --output runs/starter
python -m src.evaluate --adapter runs/starter/adapter --prompt starter --splits validation --out runs/starter_eval
```
