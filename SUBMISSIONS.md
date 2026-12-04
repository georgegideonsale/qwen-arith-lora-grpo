# Kaggle submissions

One row per file we uploaded, oldest first. Public LB is accuracy on the 180 public test rows (one row = 0.56 points). Kaggle shows the private score only after the deadline.

| # | Date (UTC) | Who (Kaggle user) | File on Kaggle | Kaggle ID | Strategy folder | SHA-256 | Public LB |
|---|---|---|---|---|---|---|---|
| 1 | 2026-12-04 22:55 | Tarun (tarun802) | dl2-sub01.csv | 59365044 | [tarun](strategies/tarun) (code not in yet) | to add | 0.97222 |
| 2 | 2026-12-04 23:04 | Tarun (tarun802) | dl2-sub02.csv | 59365230 | [tarun](strategies/tarun) (code not in yet) | to add | 0.98333 |
| 3 | 2026-12-04 23:35 | George (georgesale) | submission.csv | 59365874 | RFT v1; generation examples replaced in v2 (clean), see [rft_clean](strategies/rft_clean) | fcc8c44953c826293c1fadde7f3cd0170a335a25ad17972b074d749adac9ee30 | 0.97222 |

Row 3: RFT v1 sampled its training answers with worked examples that we later found had two sub-steps equal to test questions. The examples only appeared in the sampling prompt, never at inference, but we replaced them anyway, and only the clean v2 examples are in this repo. So row 3 can't be rebuilt from this code and won't be one of our final picks.

## Final selections

Not chosen yet. Kaggle ranks a team by the best private score among at most 2 selected submissions, and a pick has to come from a strategy folder in this repo that reproduces.
