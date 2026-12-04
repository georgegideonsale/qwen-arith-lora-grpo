# <strategy name>

Who:
What it changes from the starter baseline:
Config: `config.json`

## Run

```
python src/train.py --config strategies/<name>/config.json --out runs/<name>_s0 --seed 0
```

Seeds run:
GPU and time per seed:

## Val (300 rows)

| Seed | Val | Easy | Medium | Hard |
|---|---|---|---|---|

## Kaggle

Rows in SUBMISSIONS.md made from this folder:

## Final deliverables (only if we pick this strategy)

- adapter: `adapter/`
- submission: `submission.csv` (sha256 must match SUBMISSIONS.md)
- inference: `python src/train.py --config strategies/<name>/config.json --adapter strategies/<name>/adapter --out runs/<name>_reload`
- notebook that prints val accuracy overall and per difficulty and the trainable parameter count: `reproduce.ipynb`
