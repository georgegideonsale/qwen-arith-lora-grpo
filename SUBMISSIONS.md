# Kaggle submissions

One row per file we uploaded, oldest first. Times are US Eastern. Public LB is accuracy on the 180 public test rows (one row = 0.56 points). Kaggle shows the private score only after the deadline.

| # | Date (ET) | Who (Kaggle user) | File on Kaggle | Kaggle ID | Strategy folder | SHA-256 | Public LB |
|---|---|---|---|---|---|---|---|
| 1 | 2026-12-04 5:55 PM | Tarun (tarun802) | dl2-sub01.csv | 59365044 | [tarun](strategies/tarun) (code not in yet) | to add | 0.97222 |
| 2 | 2026-12-04 6:04 PM | Tarun (tarun802) | dl2-sub02.csv | 59365230 | [tarun](strategies/tarun) (code not in yet) | to add | 0.98333 |
| 3 | 2026-12-04 6:35 PM | George (georgesale) | submission.csv | 59365874 | [rft_v1](strategies/rft_v1): RFT v1; generation examples replaced in v2 (clean) | fcc8c44953c826293c1fadde7f3cd0170a335a25ad17972b074d749adac9ee30 | 0.97222 |
| 4 | 2026-12-05 6:34 PM | George (georgesale) | submission.csv | 59412540 | [rft_clean](strategies/rft_clean): RFT v2 (clean), seed 1 | 6eef42aa3cb4b56a5dd4f75602a4358fc732bd3902528f0fb99bbe77d9087363 | 0.97777 |

Row 3: RFT v1 sampled its training answers with worked examples that we later found had two sub-steps equal to test questions. The examples only appeared in the sampling prompt, never at inference. Its code is in this repo exactly as it ran. We replaced the examples for v2 (row 4). Row 3 won't be one of our final picks.

## Final selections

Not chosen yet. Kaggle ranks a team by the best private score among at most 2 selected submissions, and a pick has to come from a strategy folder in this repo that reproduces.
